"""Step 2: split ordered RGB views and crop the optional scene reference."""

import argparse
import os
from pathlib import Path

from PIL import Image
import torch

from .utils.colmap import subset_model, write_model
from .utils.reference import load_reference, new_directory, select_reference, write_json
from .utils.scene import chunk_ranges, ordered_images


def _reference_images(paths, payload):
    """Select unique RGB filenames in reference order, including nested COLMAP names."""
    by_name = {path.name: path for path in paths}
    selected = []
    for name in payload["image_names"]:
        filename = name.replace("\\", "/").rsplit("/", 1)[-1]
        if filename not in by_name:
            raise ValueError(f"Reference image is missing or ambiguous on disk: {name}")
        selected.append(by_name.pop(filename))
    return selected


def prepare_chunks(images, scene_key, output, reference=None):
    """Create images.json/chunk.json and optional sparse_GT for every image set.

    Images stay at their original resolution and location. References select
    registered views in their stored order; unmatched RGB files are reported.
    """
    # Preserve a symlink's public filename while resolving ancestor aliases.
    # The reference names describe the supplied RGB files, not their targets.
    paths = [Path(path).expanduser().absolute() for path in images]
    paths = [path.parent.resolve() / path.name for path in paths]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("Every input image must refer to an existing file")
    if (len(paths) < 2 or len({path.resolve() for path in paths}) != len(paths)
            or len({path.name for path in paths}) != len(paths)):
        raise ValueError("Supply at least two different images with unique filenames")
    if not isinstance(scene_key, str) or not scene_key:
        raise ValueError("scene_key must be a nonempty dataset/scene identifier")
    payload = model = None
    selected = paths
    if reference is not None:
        payload, model = load_reference(reference)
        selected = _reference_images(paths, payload)
    sizes = []
    for index, path in enumerate(selected):
        with Image.open(path) as image:
            size = (image.height, image.width)
            image.verify()
        with Image.open(path) as image:
            image.convert("RGB").load()
        if min(size) < 16:
            raise ValueError(f"Image must be at least 16 pixels on each axis: {path}")
        if payload is not None and "image_sizes_hw" in payload:
            expected = tuple(payload["image_sizes_hw"][index])
            if size != expected:
                raise ValueError(f"Reference/image size mismatch for {path.name}: {expected} vs {size}")
        sizes.append(size)
    ranges = chunk_ranges(len(selected), scene_key)
    if not ranges:
        raise ValueError("Fewer than two registered input images")
    output = Path(output).expanduser().absolute()
    # Resolve ancestor symlinks before computing relative RGB paths (e.g.
    # macOS /var -> /private/var); keep the final name for the new-output gate.
    output = output.parent.resolve() / output.name
    chunks = [output / f"chunk{index:03d}" for index in range(len(ranges))]
    with new_directory(output) as staging:
        for (first, end), destination in zip(ranges, chunks):
            chunk = staging / destination.name
            chunk.mkdir()
            names = [path.name for path in selected[first:end]]
            write_json(chunk / "images.json", [os.path.relpath(path, destination) for path in selected[first:end]])
            write_json(chunk / "chunk.json", {"scene": scene_key, "chunk": destination.name,
                       "image_names": names, "image_sizes_hw": sizes[first:end]})
            if payload is not None:
                chunk_indices = list(range(first, end))
                gt = select_reference(payload, chunk_indices, names)
                gt["image_sizes_hw"] = sizes[first:end]
                gt["meta"].update(scene=scene_key, chunk=destination.name)
                gt_dir = chunk / "sparse_GT"
                gt_dir.mkdir()
                torch.save(gt, gt_dir / "gt_reference.pt")
                if model is not None:
                    source_names = payload["image_names"][first:end]
                    write_model(subset_model(model, source_names, names), gt_dir)
        selected_paths = set(selected)
        excluded = [str(path) for path in paths if path not in selected_paths]
        write_json(staging / "scene.json", {
            "scene": scene_key, "chunks": [chunk.name for chunk in chunks],
            "input_views": len(paths), "selected_views": len(selected),
            "excluded_unregistered_images": excluded, "excluded_unregistered_count": len(excluded),
            "reference": reference is not None, "image_resize": "none",
        })
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, help="RGB directory in filename order")
    source.add_argument("--image-list", type=Path, help="Ordered JSON image list")
    parser.add_argument("--scene-key", required=True)
    parser.add_argument("--reference", type=Path, help="Optional Step 1 directory or original reference")
    parser.add_argument("--output", required=True, type=Path, help="New scene directory")
    args = parser.parse_args()
    try:
        paths = ordered_images(args.images, args.image_list)
        chunks = prepare_chunks(paths, args.scene_key, args.output, args.reference)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Prepared {len(chunks)} image set(s) in {args.output}")


if __name__ == "__main__":
    main()
