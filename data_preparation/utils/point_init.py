"""Initialize sparse world points from pinhole cameras, pixel tracks, and optional pointmaps."""

import math

import torch
import torch.nn.functional as F

from ffba.io import _integer_tensor, validate_intrinsics


def _rotation_matrix(quaternions):
    """COLMAP quaternions use scalar-first order and rotate world points into the camera."""
    q = quaternions / quaternions.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack([
        1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y,
        2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x,
        2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y,
    ], dim=-1).reshape(-1, 3, 3)


def _triangulate(projection, pixels, visible):
    """Tracks of equal length share a batched DLT solve without padding their equations."""
    count = visible.sum(dim=0)
    points = pixels.new_full((pixels.shape[1], 3), float("nan"))
    for length in torch.unique(count[count >= 2], sorted=True).tolist():
        bucket = torch.where(count == length)[0]
        for track_ids in bucket.split(4096):
            view_ids = torch.nonzero(visible[:, track_ids].T.contiguous(), as_tuple=False)
            view_ids = view_ids[:, 1].reshape(-1, length)
            xy = pixels[view_ids, track_ids[:, None].expand(-1, length)]
            cameras = projection[view_ids]
            row_x = xy[..., 0, None] * cameras[..., 2, :] - cameras[..., 0, :]
            row_y = xy[..., 1, None] * cameras[..., 2, :] - cameras[..., 1, :]
            design = torch.stack((row_x, row_y), dim=2).reshape(-1, 2 * length, 4)
            # Only the final right singular vector is needed, even on long tracks.
            _, _, vh = torch.linalg.svd(design, full_matrices=False)
            homogeneous = vh[:, -1, :]
            w = homogeneous[:, 3]
            near_zero = (torch.sign(w).clamp(min=0) * 2 - 1) * 1e-8
            divisor = torch.where(w.abs() < 1e-8, near_zero, w)
            points[track_ids] = homogeneous[:, :3] / divisor[:, None]
    return points


def _sample_pointmaps(pointmaps, confidence, pixels, visible, image_size):
    """Bilinearly sample world points, then fuse observations of the same track."""
    views, tracks = visible.shape
    height, width = image_size
    maps = pointmaps.to(pixels)
    if maps.ndim == 5 and maps.shape[0] == 1:
        maps = maps[0]
    if maps.shape == (views, height, width, 3):
        maps = maps.permute(0, 3, 1, 2)
    if maps.shape != (views, 3, height, width):
        raise ValueError("pointmaps must match the view count and image_size")
    grid = pixels.clone()
    grid[..., 0] = 2 * grid[..., 0] / max(1, width - 1) - 1
    grid[..., 1] = 2 * grid[..., 1] / max(1, height - 1) - 1
    grid = grid.unsqueeze(2)
    samples = F.grid_sample(maps, grid, align_corners=True).squeeze(-1).permute(0, 2, 1)
    if confidence is None:
        scores = pixels.new_ones((views, tracks))
    else:
        confidence = confidence.to(pixels)
        if confidence.shape == (views, height, width, 1):
            confidence = confidence[..., 0]
        if confidence.shape == (views, height, width):
            confidence = confidence.unsqueeze(1)
        if confidence.shape != (views, 1, height, width):
            raise ValueError("point_conf must supply one scalar per view and pixel")
        scores = F.grid_sample(confidence, grid, align_corners=True).reshape(views, tracks)
        scores = scores.clamp(min=0)
    weights = scores * (visible & (scores >= 0.3)).float()
    # If no confident observation survives, give each visible observation equal weight.
    fallback = (weights.sum(dim=0) <= 1e-8) & visible.any(dim=0)
    weights[:, fallback] = visible[:, fallback].float()
    return (samples * weights[..., None]).sum(dim=0) / weights.sum(dim=0).clamp(min=1e-8)[:, None]


def _project(points, rotation, translation, intrinsics, pixels, visible):
    world = points.unsqueeze(0).expand(visible.shape[0], -1, -1)
    camera = torch.einsum("vij,vsj->vsi", rotation, world) + translation[:, None, :]
    projected = torch.einsum("vij,vsj->vsi", intrinsics, camera)
    error = torch.linalg.norm(projected[..., :2] / projected[..., 2:3].clamp(min=1e-8) - pixels, dim=-1)
    valid = visible & (camera[..., 2] > 1e-6) & torch.isfinite(world).all(dim=-1)
    return error, valid


def _score_candidate(points, rotation, translation, intrinsics, pixels, visible):
    error, valid = _project(points, rotation, translation, intrinsics, pixels, visible)
    count = valid.sum(dim=0)
    mean = torch.where(valid, error, torch.zeros_like(error)).sum(dim=0) / count.clamp(min=1)
    mean = torch.where(count > 0, mean, torch.full_like(mean, float("inf")))
    positive_ratio = count.float() / visible.sum(dim=0).clamp(min=1).float()
    return mean, positive_ratio >= 0.5


@torch.no_grad()
def prepare_geometry(payload):
    """Build a geometry_init.pt dictionary from one scene in a common frontend pixel frame.

    qvecs [V,4] (wxyz) and tvecs [V,3] describe world-to-camera poses.
    M_t [V,P,2] stores finite pixel (x,y) coordinates and O_t [V,P] marks
    observed entries. intrinsics [V,3,3] and M_t share the (H,W) image_size
    canvas. Optional pointmaps [V,H,W,3] give world XYZ, with optional
    point_conf [V,H,W]. A per-view original-to-canvas transform allows the
    output intrinsics and tracks to be restored to the original images.
    """
    pixels = payload["M_t"].float()
    if pixels.ndim != 3 or pixels.shape[-1] != 2:
        raise ValueError("M_t must have shape [views, tracks, 2]")
    views, tracks, _ = pixels.shape
    visibility = payload["O_t"].to(device=pixels.device)
    if not torch.isfinite(visibility).all():
        raise ValueError("O_t must contain finite visibility values")
    if not ((visibility == 0) | (visibility == 1)).all():
        raise ValueError("O_t must contain binary 0/1 visibility values")
    visible = visibility > 0.5
    if views < 2 or visible.shape != (views, tracks):
        raise ValueError("At least two views and a matching [views, tracks] O_t are required")
    if not torch.isfinite(pixels).all():
        raise ValueError("Use finite pixel coordinates and mark missing observations in O_t")
    q = payload["qvecs"].to(pixels)
    t = payload["tvecs"].to(pixels)
    k = payload["intrinsics"].to(pixels)
    if q.shape != (views, 4) or t.shape != (views, 3) or k.shape != (views, 3, 3):
        raise ValueError("Expected qvecs [V,4], tvecs [V,3], and intrinsics [V,3,3]")
    q_norm = q.norm(dim=-1)
    if (not all(torch.isfinite(a).all() for a in (q, t, k, q_norm))
            or (q_norm < 1e-8).any()):
        raise ValueError("Cameras must be finite and each quaternion must be nonzero")
    validate_intrinsics(k)
    if not isinstance(payload["image_names"], (list, tuple)):
        raise ValueError("image_names must be a list of unique strings")
    names = list(payload["image_names"])
    if (len(names) != views or not all(isinstance(n, str) and n for n in names)
            or len(set(names)) != views):
        raise ValueError("image_names must contain one unique filename per view")
    canvas_size = _integer_tensor(payload["image_size"], "image_size")
    if canvas_size.shape != (2,) or (canvas_size <= 0).any():
        raise ValueError("image_size must be the frontend canvas height and width")
    canvas = tuple(canvas_size.tolist())

    r = _rotation_matrix(q)
    projection = k @ torch.cat([r, t[:, :, None]], dim=2)
    points = _triangulate(projection, pixels, visible)
    supported = visible.sum(dim=0) >= 2
    if payload.get("pointmaps") is not None and tracks:
        pm = _sample_pointmaps(payload["pointmaps"], payload.get("point_conf"), pixels, visible, canvas)
        pm_error, pm_front = _score_candidate(pm, r, t, k, pixels, visible)
        dlt_error, dlt_front = _score_candidate(points, r, t, k, pixels, visible)
        use_dlt = dlt_front & (~pm_front | (dlt_error <= pm_error))
        points = torch.where(use_dlt[:, None], points, pm)
    keep = supported & torch.isfinite(points).all(dim=-1)
    points, pixels, visible = points[keep], pixels[:, keep], visible[:, keep]
    error, in_front = _project(points, r, t, k, pixels, visible)
    good = in_front & (error <= 10.0)  # Filter in frontend pixels before restoring the image frame.
    keep = good.sum(dim=0) >= 2
    points, pixels, visible = points[keep], pixels[:, keep], good[:, keep]

    transforms = payload.get("image_transforms")
    sizes = payload.get("original_sizes")
    if (transforms is None) != (sizes is None):
        raise ValueError("Provide original_sizes and image_transforms together")
    sizes = _integer_tensor(sizes if sizes is not None else [canvas] * views, "original_sizes")
    if sizes.shape != (views, 2) or (sizes <= 0).any():
        raise ValueError("original_sizes must contain a positive (height, width) per view")
    sizes = [tuple(size) for size in sizes.tolist()]
    if transforms is not None:
        if len(transforms) != views:
            raise ValueError("image_transforms must contain one mapping for each view")
        k = k.clone()
        for view, transform in enumerate(transforms):
            sx, sy = float(transform["scale_x_to_ff"]), float(transform["scale_y_to_ff"])
            dx, dy = float(transform["pad_left_to_ff"]), float(transform["pad_top_to_ff"])
            if not all(map(math.isfinite, (sx, sy, dx, dy))) or min(sx, sy) <= 0:
                raise ValueError("Pixel transforms require positive scales and finite offsets")
            k[view, 0, 0] /= sx
            k[view, 0, 2] = (k[view, 0, 2] - dx) / sx
            k[view, 1, 1] /= sy
            k[view, 1, 2] = (k[view, 1, 2] - dy) / sy
            pixels[view, :, 0] = (pixels[view, :, 0] - dx) / sx
            pixels[view, :, 1] = (pixels[view, :, 1] - dy) / sy
    size = tuple(sorted(axis)[views // 2] for axis in zip(*sizes))
    return {
        "qvecs": q.cpu(), "tvecs": t.cpu(), "intrinsics": k.cpu(), "points3d": points.cpu(),
        "M_t": pixels.cpu(), "O_t": visible.cpu(), "image_names": names, "image_size": size,
        "meta": {"export_image_sizes_hw": sizes, "ff_image_size_hw": canvas},
    }
