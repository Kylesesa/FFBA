"""Deep supervision on confidence-weighted, resolution-normalized reprojection errors."""

import torch

from .pose import quat_to_mat


def reprojection_loss(predictions, M_t, O_t, image_sizes_hw):
    """Return the scalar training objective for one graph.

    M_t contains pixel observations and O_t specifies which ones exist. Each
    layer supervises all original observations whose camera-space depth exceeds
    0.1, including edges pruned from that layer's message passing. Per-view
    image sizes must correspond to the intrinsics and observations.
    """
    if not predictions:
        raise ValueError("At least one layer prediction is required")
    views, points = torch.where(O_t if O_t.dtype == torch.bool else O_t > 0.5)
    pixels = M_t[views, points]
    sizes = torch.as_tensor(image_sizes_hw, device=M_t.device, dtype=M_t.dtype)
    if sizes.shape == (2,):
        sizes = sizes.expand(O_t.shape[0], -1)
    if sizes.shape != (O_t.shape[0], 2):
        raise ValueError(f"Expected image_sizes_hw [views,2], received {tuple(sizes.shape)}")
    edge_sizes = sizes[views]
    total = 0.0
    has_supervision = False
    for index, prediction in enumerate(predictions):
        pose = prediction["V_pred"]
        rotation = quat_to_mat(pose[:, 3:7])
        translation = pose[:, :3, None]
        # Express both cameras and points in the first camera's coordinate frame.
        first_rotation, first_translation = rotation[0], translation[0]
        relative_rotation = torch.matmul(rotation, first_rotation.t().unsqueeze(0))
        relative_translation = translation - torch.matmul(relative_rotation, first_translation.unsqueeze(0))
        aligned_points = torch.matmul(first_rotation.unsqueeze(0), prediction["S_pred"].unsqueeze(-1))
        aligned_points = (aligned_points + first_translation.unsqueeze(0)).squeeze(-1)
        camera = (
            torch.bmm(relative_rotation[views], aligned_points[points].unsqueeze(-1))
            + relative_translation[views]
        ).squeeze(-1)
        positive = camera[:, 2] > 0.1
        if positive.any():
            has_supervision = True
            K = prediction["K_pred"][views][positive]
            projected = (K @ camera[positive].unsqueeze(-1)).squeeze(-1)
            measured = pixels[positive]
            dx = projected[:, 0] / (projected[:, 2] + 1e-6) - measured[:, 0]
            dy = projected[:, 1] / (projected[:, 2] + 1e-6) - measured[:, 1]
            long_edge = edge_sizes[positive].max(dim=-1).values.clamp_min(1.0)
            residual = torch.stack([dx, dy], dim=-1) * (2.0 / long_edge).unsqueeze(-1)
            rho = torch.linalg.norm(residual, dim=-1) / 0.01
            confidence = prediction["confidence"][positive].clamp_min(1e-6)
            layer_loss = (confidence * rho - 0.2 * torch.log(confidence)).mean()
        else:
            # No positive-depth projection contributes to this layer's loss.
            layer_loss = pose.sum() * 0.0
        total = total + layer_loss * (0.8 ** (len(predictions) - index - 1))
    if not has_supervision:
        raise ValueError("No observation has depth > 0.1 in any FFBA layer. Check scene scale and camera poses.")
    return total
