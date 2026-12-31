"""Validated camera references and atomic creation of new preparation directories."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ffba.io import _integer_tensor, validate_intrinsics
from .colmap import camera_intrinsics, read_model, resolve_model


@contextmanager
def new_directory(output):
    """Build beside the destination; publish only a complete, previously absent directory."""
    output = Path(output).expanduser().absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ffba_prepare_", dir=output.parent) as temporary:
        staging = Path(temporary) / "output"
        staging.mkdir()
        yield staging
        if os.path.lexists(output):
            raise FileExistsError(f"Output appeared while preparing: {output}")
        staging.rename(output)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def validate_reference(payload):
    """Accept pose-only references; preserve optional intrinsics and per-view image sizes."""
    if not isinstance(payload, dict):
        raise ValueError("Reference must contain a dictionary")
    names = payload.get("image_names")
    if (not isinstance(names, (list, tuple)) or len(names) < 2
            or not all(isinstance(name, str) and name and "\n" not in name and "\r" not in name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Reference needs at least two unique image names")
    q = torch.as_tensor(payload["qvecs"]).detach().cpu().float()
    t = torch.as_tensor(payload["tvecs"]).detach().cpu().float()
    if q.shape != (len(names), 4) or t.shape != (len(names), 3):
        raise ValueError("Reference qvecs/tvecs must have shape [views,4]/[views,3]")
    norm = q.norm(dim=-1)
    if (not all(torch.isfinite(value).all() for value in (q, t, norm)) or (norm <= 0).any()):
        raise ValueError("Reference poses must be finite with nonzero quaternions")
    result = dict(image_names=list(names), qvecs=q, tvecs=t)
    if payload.get("intrinsics") is not None:
        intrinsics = torch.as_tensor(payload["intrinsics"]).detach().cpu().float()
        validate_intrinsics(intrinsics)
        if len(intrinsics) != len(names):
            raise ValueError("Reference intrinsics and image names must have the same length")
        result["intrinsics"] = intrinsics
    meta = payload.get("meta") or {}
    if not isinstance(meta, dict):
        raise ValueError("Reference metadata must be a dictionary")
    sizes = payload.get("image_sizes_hw", payload.get("chunk_image_sizes_hw"))
    if sizes is None:
        sizes = payload.get("original_image_sizes_hw", meta.get("export_image_sizes_hw"))
    if sizes is not None:
        sizes = _integer_tensor(sizes, "Reference image sizes").cpu()
        if sizes.shape != (len(names), 2) or (sizes <= 0).any():
            raise ValueError("Reference sizes must contain a positive [height,width] per view")
        result["image_sizes_hw"] = sizes.tolist()
    result["meta"] = {
        "reference_type": "dataset_or_colmap_reference",
        "is_metric_true_gt": bool(meta.get("is_metric_true_gt", False)),
    }
    return result


def reference_from_model(model):
    cameras, images, _ = model
    ordered = sorted(images.values(), key=lambda image: image.id)
    return validate_reference({
        "image_names": [image.name for image in ordered],
        "qvecs": torch.from_numpy(np.stack([image.qvec for image in ordered])),
        "tvecs": torch.from_numpy(np.stack([image.tvec for image in ordered])),
        "intrinsics": torch.from_numpy(np.stack([camera_intrinsics(cameras[image.camera_id]) for image in ordered])),
        "image_sizes_hw": [(cameras[image.camera_id].height, cameras[image.camera_id].width) for image in ordered],
    })


def load_reference(reference):
    """Return a camera payload and an optional full COLMAP model."""
    path = Path(reference).expanduser().resolve(strict=True)
    if path.is_file():
        if path.suffix != ".pt":
            raise ValueError("Reference files must be .pt; pass a directory for COLMAP")
        return validate_reference(torch.load(path, map_location="cpu", weights_only=True)), None
    model = None
    try:
        resolve_model(path)
    except FileNotFoundError:
        pass
    else:
        model = read_model(path)
    pt_path = path / "gt_reference.pt"
    if pt_path.is_file():
        payload = validate_reference(torch.load(pt_path, map_location="cpu", weights_only=True))
        if model is not None:
            model_payload = reference_from_model(model)
            lookup = {name: index for index, name in enumerate(model_payload["image_names"])}
            if set(payload["image_names"]) != set(lookup):
                raise ValueError("Reference tensor and COLMAP model contain different views")
            indices = [lookup[name] for name in payload["image_names"]]
            for key in ("qvecs", "tvecs"):
                if not torch.equal(payload[key], model_payload[key][indices]):
                    raise ValueError(f"Reference tensor and COLMAP model disagree on {key}")
        return payload, model
    if model is None:
        raise FileNotFoundError(f"No gt_reference.pt or complete COLMAP model under {path}")
    return reference_from_model(model), model


def select_reference(payload, indices, names):
    result = {
        "image_names": list(names),
        "source_image_names": [payload["image_names"][index] for index in indices],
        "qvecs": payload["qvecs"][indices], "tvecs": payload["tvecs"][indices],
        "meta": dict(payload["meta"]),
    }
    if "intrinsics" in payload:
        result["intrinsics"] = payload["intrinsics"][indices]
    if "image_sizes_hw" in payload:
        result["image_sizes_hw"] = [payload["image_sizes_hw"][index] for index in indices]
    return result
