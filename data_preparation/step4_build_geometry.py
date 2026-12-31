"""Step 4: initialize cameras and 3D points from RGB and the shared Step 3 tracks."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from ffba.io import atomic_output
from .utils.models import predict_model
from .utils.point_init import prepare_geometry
from .utils.scene import ordered_images


@torch.inference_mode()
def predict_geometry(paths, tracks, method, checkpoint, device="cuda", repo_root=None):
    """Transform a copy of the shared observations into this model's pixel frame."""
    from .utils.images import load_model_images

    paths = [Path(path) for path in paths]
    names = [path.name for path in paths]
    if tracks.get("coordinate_space") != "original_image_pixels" or tracks["image_names"] != names:
        raise ValueError("Step 3 tracks must match the image order and source pixel coordinates")
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    if repo_root is not None:
        root = Path(repo_root).resolve(strict=True)
        for directory in (root, root / "src"):
            if directory.is_dir() and str(directory) not in sys.path:
                sys.path.insert(0, str(directory))
    images, sizes, transforms = load_model_images(paths, method)
    if [tuple(size) for size in tracks["original_sizes"]] != sizes:
        raise ValueError("Image dimensions changed after Step 3")
    device = torch.device(device)
    measurement = tracks["M_t"].to(device)
    visible = tracks["O_t"].to(device)
    if (measurement.ndim != 3 or measurement.shape[0] != len(paths) or measurement.shape[2] != 2
            or visible.shape != measurement.shape[:2] or not torch.isfinite(measurement).all()
            or not ((visible == 0) | (visible == 1)).all()):
        raise ValueError("Malformed Step 3 coordinates or visibility")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        # LightGlue enables this in Step 3; standalone Step 4 must use the same kernels.
        torch.backends.cudnn.deterministic = True
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(42)
        rng = tracks.get("rng_state", {})
        if "cpu" in rng:
            torch.set_rng_state(rng["cpu"].cpu())
        if device.type == "cuda" and "cuda" in rng:
            torch.cuda.set_rng_state(rng["cuda"].cpu(), device)
        prediction = predict_model(images, method, checkpoint, device)
    return initialize_tracks(prediction, names, images.shape[-2:], measurement, visible,
                             original_sizes=sizes, image_transforms=transforms)


def initialize_tracks(prediction, image_names, image_size, tracks, visibility, *,
                      original_sizes=None, image_transforms=None):
    """Initialize on the GFM canvas, optionally mapping from and back to source pixels."""
    if image_transforms is not None:
        if len(image_transforms) != len(image_names):
            raise ValueError("Provide a source-to-canvas transform for each image")
        tracks = tracks.float().clone()
        visibility = visibility.clone()
        for view, transform in enumerate(image_transforms):
            xy = tracks[view]
            xy[:, 0] = xy[:, 0] * transform["scale_x_to_ff"] + transform["pad_left_to_ff"]
            xy[:, 1] = xy[:, 1] * transform["scale_y_to_ff"] + transform["pad_top_to_ff"]
            left, top, right, bottom = transform["content_box"]
            # A cropped observation cannot re-enter the view through white batch padding.
            inside = ((xy[:, 0] >= left) & (xy[:, 0] <= right - 1) &
                      (xy[:, 1] >= top) & (xy[:, 1] <= bottom - 1))
            visibility[view] *= inside
    return prepare_geometry(dict(prediction, M_t=tracks, O_t=visibility, image_names=image_names,
                                 image_size=tuple(image_size), original_sizes=original_sizes,
                                 image_transforms=image_transforms))


def _require_points(geometry):
    if len(geometry["points3d"]) == 0:
        raise ValueError("No track retained two positive-depth observations within 10 frontend pixels")


def build_chunk_geometry(chunk, method, checkpoint, device="cuda", repo_root=None):
    from .utils.colmap import export_geometry

    chunk = Path(chunk)
    output = chunk / f"sparse_{method}"
    if output.exists():
        raise FileExistsError(f"Geometry already exists: {output}")
    paths = ordered_images(image_list=chunk / "images.json")
    tracks = torch.load(chunk / "tracks_aliked_lightglue" / "tracks.pt", map_location="cpu", weights_only=True)
    geometry = predict_geometry(paths, tracks, method, checkpoint, device, repo_root)
    _require_points(geometry)
    with TemporaryDirectory(dir=chunk) as temporary:
        staging = Path(temporary) / "sparse"
        staging.mkdir()
        torch.save(geometry, staging / "geometry_init.pt")
        export_geometry(geometry, staging)
        staging.rename(output)
    print(f"Step 4 ({method}): {len(geometry['points3d'])} points → {output}")
    return output / "geometry_init.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--chunk", type=Path, help="Step 2 image set with saved Step 3 tracks")
    source.add_argument("--input", type=Path, help="Precomputed cameras, tracks and optional pointmaps (.pt)")
    parser.add_argument("--method", choices=["omega", "vggt", "pi3"])
    parser.add_argument("--model-weights", type=Path)
    parser.add_argument("--model-repo", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="Destination geometry_init.pt for --input only")
    args = parser.parse_args()
    if args.chunk is not None:
        if not args.method or args.model_weights is None or args.output is not None:
            parser.error("--chunk requires --method and --model-weights; output is sparse_<method>/")
        build_chunk_geometry(args.chunk, args.method, args.model_weights, args.device, args.model_repo)
    else:
        if args.output is None or args.method or args.model_weights or args.model_repo:
            parser.error("--input requires --output and does not use RGB model options")
        if args.output.exists() or args.output.resolve() == args.input.resolve():
            parser.error("Choose a new output file distinct from the input")
        geometry = prepare_geometry(torch.load(args.input, map_location=args.device, weights_only=True))
        _require_points(geometry)
        with atomic_output(args.output) as staging:
            torch.save(geometry, staging)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
