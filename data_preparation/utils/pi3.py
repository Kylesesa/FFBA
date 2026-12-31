"""Fit per-view pinhole intrinsics and depth offsets to Pi3X local point maps."""

import math

import numpy as np
import torch
from torch.nn import functional as F


def _fit_view(uv, points):
    """Fit normalized focal length and a depth offset for one point map.

    Keep x/y and z in separate float64 arrays. Besides avoiding repeated
    slicing, this preserves the reduction order used by the calibration
    solver when it estimates finite-difference derivatives.
    """
    from scipy.optimize import least_squares

    uv = uv.reshape(-1, 2).astype(np.float64)
    xy = points[..., :2].reshape(-1, 2).astype(np.float64)
    z = points[..., 2].reshape(-1).astype(np.float64)
    keep = np.isfinite(uv).all(1) & np.isfinite(xy).all(1) & np.isfinite(z)
    uv, xy, z = uv[keep], xy[keep], z[keep]
    if len(uv) < 2:
        return 1.0, 0.0

    def project(shift):
        denominator = z + shift
        denominator = np.where(
            np.abs(denominator) > 1e-6,
            denominator,
            np.sign(denominator + 1e-12) * 1e-6,
        )
        projected_xy = xy / denominator[:, None]
        norm = np.square(projected_xy).sum()
        focal = (projected_xy * uv).sum() / norm if norm >= 1e-12 else 1.0
        return projected_xy, focal, norm

    def residual(shift):
        projected_xy, focal, norm = project(float(shift[0]))
        return (focal * projected_xy - uv).ravel() if norm >= 1e-12 else np.zeros(uv.size)

    solution = least_squares(residual, x0=np.array([0.0]), ftol=1e-3, method="lm")
    shift = np.float32(solution.x[0])
    _, focal, _ = project(float(shift))
    return float(np.float32(focal)), float(shift)


def calibrate(output):
    """Use the first predicted camera as the world frame of the resulting points."""
    points = output["local_points"][0].float()
    confidence = output.get("depth_conf")
    if confidence is None:
        confidence = output["conf"]
    confidence = confidence[0].float().reshape(points.shape[:-1]).sigmoid()
    views, h, w, _ = points.shape
    aspect = w / h
    diagonal = math.sqrt(1.0 + aspect**2)
    span_x, span_y = aspect / diagonal, 1.0 / diagonal
    u = torch.linspace(-span_x * (w-1) / w, span_x * (w-1) / w, w, device=points.device)
    v = torch.linspace(-span_y * (h-1) / h, span_y * (h-1) / h, h, device=points.device)
    uv = torch.stack(torch.meshgrid(u, v, indexing="xy"), -1)
    uv = F.interpolate(uv.permute(2, 0, 1)[None], size=(64, 64), mode="nearest")[0]
    uv = uv.permute(1, 2, 0).cpu().numpy()
    sample = F.interpolate(points.permute(0, 3, 1, 2), size=(64, 64), mode="nearest")
    sample = sample.permute(0, 2, 3, 1).cpu().numpy()
    masks = F.interpolate((confidence > 0.1).float()[:, None], size=(64, 64), mode="nearest")
    masks = masks[:, 0].bool().cpu().numpy()
    fits = [_fit_view(uv[mask], xyz[mask]) for mask, xyz in zip(masks, sample)]
    focal, shift = points.new_tensor(fits).T
    intrinsics = points.new_zeros(views, 3, 3)
    intrinsics[:, 0, 0] = focal / 2.0 * diagonal / aspect * w
    intrinsics[:, 1, 1] = focal / 2.0 * diagonal * h
    intrinsics[:, 0, 2], intrinsics[:, 1, 2], intrinsics[:, 2, 2] = w // 2, h // 2, 1
    cameras = output["camera_poses"][0].float()
    world_to_camera = torch.linalg.inv(cameras) @ cameras[:1]
    depth = points[..., 2] + shift[:, None, None]
    return world_to_camera, intrinsics, depth, confidence


def chunk_conv_heads(model):
    """Split only independent per-view convolutions; global attention sees every view."""
    from functools import partial
    from weakref import WeakMethod
    from pi3.models.layers.conv_head import ConvHead

    def forward(original_ref, hidden_states, image=None, patch_h=None, patch_w=None):
        original = original_ref()
        if original is None:
            raise RuntimeError("The Pi3 convolution head has already been released")
        if hidden_states.shape[0] <= 32:
            return original(hidden_states, image=image, patch_h=patch_h, patch_w=patch_w)
        outputs = []
        for start in range(0, len(hidden_states), 32):
            subset = slice(start, start+32)
            rgb = None if image is None else image[subset]
            outputs.append(original(hidden_states[subset], image=rgb, patch_h=patch_h, patch_w=patch_w))
        if isinstance(outputs[0], torch.Tensor):
            return torch.cat(outputs, dim=0)
        return type(outputs[0])(torch.cat(parts, dim=0) for parts in zip(*outputs))

    for head in model.modules():
        if isinstance(head, ConvHead) and not getattr(head, "_ffba_view_chunked", False):
            # A strong reference to head.forward would create a cycle that keeps
            # its GPU weights alive until Python's cyclic garbage collector runs.
            head.forward = partial(forward, WeakMethod(head.forward))
            head._ffba_view_chunked = True
