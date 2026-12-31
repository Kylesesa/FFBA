"""Camera and projection metrics for a pinhole reconstruction."""

import torch


def rotations_wxyz(quaternions):
    """Convert COLMAP world-to-camera quaternions to rotation matrices."""
    q = quaternions.float()
    if q.ndim != 2 or q.shape[-1] != 4:
        raise ValueError("Expected quaternions [views,4] in COLMAP wxyz order")
    norm = q.norm(dim=-1, keepdim=True)
    if (norm <= 0).any() or not torch.isfinite(norm).all():
        raise ValueError("Invalid world-to-camera quaternion")
    w, x, y, z = (q / norm).unbind(-1)
    return torch.stack((
        1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
        2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
        2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y),
    ), dim=-1).reshape(-1, 3, 3)


def projection_errors(rotations, translations, intrinsics, points, xy, view, point, sizes):
    """One error per measured edge. Projection accepts both signs of nonzero depth."""
    rotations, translations, intrinsics = rotations.double(), translations.double(), intrinsics.double()
    points, xy = points.double(), xy.double()
    if not len(view):
        return tuple(points.new_empty(0) for _ in range(3))
    per_pixel = 1024.0 / sizes.double().max(dim=-1).values
    distances, angles, depths = [], [], []
    # Indexing a full [E,3,3] matrix for every observation can exhaust host memory.
    for start in range(0, len(view), 65536):
        sl = slice(start, start + 65536)
        v = view[sl]
        camera = (rotations[v] @ points[point[sl]].unsqueeze(-1)).squeeze(-1) + translations[v]
        k = intrinsics[v]
        projected = (k @ camera.unsqueeze(-1)).squeeze(-1)
        valid = (camera[:, 2].abs() > 1e-12) & (projected[:, 2] != 0)
        uv = projected[:, :2] / projected[:, 2:]
        distance = (uv - xy[sl]).norm(dim=-1) * per_pixel[v]
        distances.append(distance.masked_fill(~valid, float("nan")))

        ray_xy = (xy[sl] - k[:, :2, 2]) / k[:, [0, 1], [0, 1]]
        observed = torch.cat((ray_xy, torch.ones_like(ray_xy[:, :1])), dim=-1)
        observed = observed / observed.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        predicted = camera / camera.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        sine = torch.cross(predicted, observed, dim=-1).norm(dim=-1)
        cosine = (predicted * observed).sum(dim=-1)
        angles.append(torch.rad2deg(torch.atan2(sine, cosine)))
        depths.append(camera[:, 2])
    return torch.cat(distances), torch.cat(angles), torch.cat(depths)


def projection_summary(errors, selection, common_valid=None):
    """Count method-specific validity and average both variants on the same usable edges."""
    distance, angle, depth = errors
    method_valid = selection & torch.isfinite(distance) & torch.isfinite(angle)
    usable = method_valid if common_valid is None else method_valid & common_valid
    count = int(usable.sum())
    return {
        "input_edges": int(selection.sum()),
        "method_valid_edges": int(method_valid.sum()),
        "valid_edges": count,
        "nonpositive_depth_edges": int(((depth <= 0) & usable).sum()),
        "pixel_mae_le1024": float(distance[usable].mean()) if count else None,
        "angular_mean_deg": float(angle[usable].mean()) if count else None,
    }


def _trajectory(rotation_c2w, centers):
    trajectory = torch.eye(4, dtype=centers.dtype).repeat(len(centers), 1, 1)
    trajectory[:, :3, :3] = rotation_c2w
    trajectory[:, :3, 3] = centers
    return trajectory


def _auc(errors, threshold):
    """Normalized, trapezoidal AUC. An error equal to the threshold is included."""
    if not len(errors):
        return None
    errors = errors.sort().values
    keep = errors[errors <= threshold]
    if not len(keep):
        return 0.0
    recall = torch.arange(1, len(keep) + 1, dtype=errors.dtype) / len(errors)
    curve_x = torch.cat((errors.new_zeros(1), keep, errors.new_tensor([threshold])))
    curve_y = torch.cat((errors.new_zeros(1), recall, recall[-1:]))
    return 100.0 * float(torch.trapz(curve_y, curve_x) / threshold)


def camera_metrics(rotations, translations, gt_rotations, gt_translations):
    """Sim(3) center alignment, adjacent-frame RPE and all-pairs relative pose AUC."""
    rotations, gt_rotations = rotations.float(), gt_rotations.float()
    translations, gt_translations = translations.float(), gt_translations.float()
    if rotations.shape != gt_rotations.shape or translations.shape != gt_translations.shape:
        raise ValueError("GT and prediction shapes disagree")
    if rotations.shape != (len(rotations), 3, 3) or translations.shape != (len(rotations), 3):
        raise ValueError("Camera metrics expect rotations [views,3,3] and translations [views,3]")
    if len(rotations) < 2 or not all(torch.isfinite(t).all() for t in
                                     (rotations, translations, gt_rotations, gt_translations)):
        raise ValueError("Camera metrics need at least two finite poses")
    pred_c2w = rotations.transpose(-1, -2)
    gt_c2w = gt_rotations.transpose(-1, -2)
    centers = -(pred_c2w @ translations.unsqueeze(-1)).squeeze(-1)
    gt_centers = -(gt_c2w @ gt_translations.unsqueeze(-1)).squeeze(-1)
    pc, gc = centers - centers.mean(0), gt_centers - gt_centers.mean(0)
    u, singular, vh = torch.linalg.svd((pc.T @ gc) / len(centers))
    sign = torch.eye(3, dtype=pc.dtype)
    if torch.det(vh.T @ u.T) < 0:
        sign[-1, -1] = -1
    align = vh.T @ sign @ u.T
    variance = pc.square().sum() / len(centers)
    scale = (sign.diag() * singular).sum() / variance.clamp_min(1e-8)
    offset = gt_centers.mean(0) - scale * (align @ centers.mean(0))
    aligned_centers = scale * (centers @ align.T) + offset
    pred = _trajectory(align @ pred_c2w, aligned_centers)
    ref = _trajectory(gt_c2w, gt_centers)

    # The benchmark uses float32 and evaluates translation after Sim(3) alignment.
    i, j = torch.triu_indices(len(centers), len(centers), offset=1)
    relative = torch.linalg.inv(pred[i]) @ pred[j]
    target = torch.linalg.inv(ref[i]) @ ref[j]
    error = torch.linalg.inv(target) @ relative
    trace = error[:, :3, :3].diagonal(dim1=-2, dim2=-1).sum(-1)
    rotation_deg = torch.rad2deg(torch.acos(((trace - 1) / 2).clamp(-1, 1)))
    translation_error = error[:, :3, 3].norm(dim=-1)
    direction, gt_direction = relative[:, :3, 3], target[:, :3, 3]
    norm, gt_norm = direction.norm(dim=-1), gt_direction.norm(dim=-1)
    valid = (norm > 1e-8) & (gt_norm > 1e-8)
    cosine = (direction[valid] * gt_direction[valid]).sum(-1) / (norm[valid] * gt_norm[valid])
    angle = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
    joint_error = torch.maximum(rotation_deg[valid], angle)
    adjacent = j == i + 1
    return {
        "ate_sim3_rmse": float((aligned_centers - gt_centers).norm(dim=-1).square().mean().sqrt()),
        "rpe_trans_rmse": float(translation_error[adjacent].square().mean().sqrt()),
        "rpe_rot_deg": float(rotation_deg[adjacent].mean()),
        "views": len(centers),
        "pair_count": len(i),
        "direction_pair_count": int(valid.sum()),
        **{f"auc@{threshold}": _auc(joint_error, threshold) for threshold in (1, 3, 5)},
    }
