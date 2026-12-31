"""Prepare a source scene through references, image sets, shared tracks, and geometry."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .step1_prepare_reference import prepare_reference
from .step2_prepare_chunks import prepare_chunks
from .step3_build_tracks import build_chunk_tracks
from .step4_build_geometry import build_chunk_geometry
from .utils.scene import ordered_images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, help="Source RGB directory in filename order")
    source.add_argument("--image-list", type=Path, help="Ordered JSON array of image paths")
    parser.add_argument("--scene-key", required=True, help="Stable source-scene ID, e.g. dataset/scene01")
    parser.add_argument("--reference", type=Path, help="Optional existing COLMAP model or gt_reference.pt")
    parser.add_argument("--method", choices=["omega", "vggt", "pi3"], required=True)
    parser.add_argument("--model-weights", type=Path, required=True)
    parser.add_argument("--model-repo", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this source scene")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory; use individual steps to continue an existing scene")
    if not args.model_weights.is_file():
        parser.error(f"Model weights do not exist: {args.model_weights}")
    paths = ordered_images(args.images, args.image_list)
    # Step 1 prepares an existing reference only. RGB-only use needs no reference.
    if args.reference is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temporary:
            reference = prepare_reference(args.reference, Path(temporary) / "reference")
            chunks = prepare_chunks(paths, args.scene_key, args.output, reference=reference)
    else:
        chunks = prepare_chunks(paths, args.scene_key, args.output)
    for chunk in chunks:
        build_chunk_tracks(chunk, args.device)
        build_chunk_geometry(chunk, args.method, args.model_weights, args.device, args.model_repo)


if __name__ == "__main__":
    main()
