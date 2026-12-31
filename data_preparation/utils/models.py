"""Step 4 adapters: map each initializer into world-to-camera pinhole geometry."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch


def _world_points(depth, intrinsics, extrinsics):
    v, h, w = depth.shape
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32, device=depth.device),
                          torch.arange(w, dtype=torch.float32, device=depth.device), indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), -1).reshape(-1, 3)
    points = []
    for view in range(v):
        cam = (pixels @ torch.linalg.inv(intrinsics[view]).T) * depth[view].reshape(-1, 1)
        world = (cam - extrinsics[view, :3, 3]) @ extrinsics[view, :3, :3]
        points.append(world.reshape(h, w, 3))
    return torch.stack(points)


def _quaternions(extrinsics):
    """COLMAP wxyz convention, with the nonnegative real part chosen consistently."""
    quats = []
    for rotation in extrinsics[:, :3, :3].detach().cpu().numpy():
        a, b, c, d, e, f, g, h, i = rotation.flat
        matrix = np.array([[a-e-i, 0, 0, 0], [b+d, e-a-i, 0, 0],
                           [c+g, f+h, i-a-e, 0], [h-f, c-g, d-b, a+e+i]]) / 3.0
        _, vectors = np.linalg.eigh(matrix)
        quat = vectors[[3, 0, 1, 2], -1]
        quats.append(-quat if quat[0] < 0 else quat)
    return extrinsics.new_tensor(np.stack(quats))


def _load_weights(model, checkpoint, method):
    path = Path(checkpoint)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("state_dict", "model", "model_state_dict"):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
    state = {key.removeprefix("module."): tensor for key, tensor in state.items()}
    # Official VGGT and Pi3X files also include heads disabled by the RGB protocol.
    excluded = {"vggt": ("track_head.",),
                "pi3": ("depth_encoder.", "depth_emb", "ray_embed.", "pose_inject_blk."),
                "omega": ()}[method]
    active = {key: tensor for key, tensor in state.items() if not key.startswith(excluded)}
    model.load_state_dict(active, strict=True)


@torch.inference_mode()
def predict_model(images, method, checkpoint, device):
    if method == "vggt":
        from vggt.models.vggt import VGGT

        model = VGGT(enable_camera=True, enable_depth=True, enable_point=True, enable_track=False)
    elif method == "omega":
        from vggt_omega.models import VGGTOmega

        model = VGGTOmega(enable_alignment=False)
    elif method == "pi3":
        from pi3.models.pi3x import Pi3X
        from .pi3 import chunk_conv_heads

        model = Pi3X(use_multimodal=False)
        chunk_conv_heads(model)
    else:
        raise ValueError(f"Unknown initializer {method!r}.")
    _load_weights(model, checkpoint, method)
    model.eval().requires_grad_(False).to(device)
    images = images.to(device)
    amp = nullcontext()
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        amp = torch.autocast("cuda", dtype=dtype)
    with amp:
        if method == "pi3":
            output = model(imgs=images[None])
        else:
            output = model(images if method == "omega" else images[None])
        shape = output.get("images", images).shape[-2:]
        return decode_predictions(output, method, shape)


def decode_predictions(output, method, image_size):
    """Decode one batched GFM prediction on its input pixel canvas."""
    if method == "vggt":
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri as decode_camera
    elif method == "omega":
        from vggt_omega.utils.pose_enc import encoding_to_camera as decode_camera
    elif method != "pi3":
        raise ValueError(f"Unknown initializer {method!r}.")

    poses = output["camera_poses" if method == "pi3" else "pose_enc"]
    if poses.shape[0] != 1:
        raise ValueError("Decode one scene at a time, with batch size 1")
    if method != "pi3":
        cameras, intrinsics = decode_camera(poses, image_size)
        cameras, intrinsics = cameras[0].float(), intrinsics[0].float()

    # Only the frontend and its camera decoder use mixed precision.
    with torch.autocast(poses.device.type, enabled=False):
        if method == "pi3":
            from .pi3 import calibrate

            cameras, intrinsics, depth, confidence = calibrate(output)
            points = _world_points(depth, intrinsics, cameras)
        elif method == "omega":
            depth = output["depth"][0].float()
            if depth.ndim == 4:
                depth = depth[..., 0] if depth.shape[-1] == 1 else depth.squeeze(1)
            points = _world_points(depth, intrinsics, cameras)
            confidence = output["depth_conf"][0].float()
        else:
            points = output["world_points"][0].float()
            confidence = output["world_points_conf"][0].float()
        return dict(qvecs=_quaternions(cameras), tvecs=cameras[:, :3, 3],
                    intrinsics=intrinsics, pointmaps=points, point_conf=confidence)
