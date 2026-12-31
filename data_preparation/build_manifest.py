"""Build a training manifest from completed Step2–4 scene directories."""

import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ffba.data import Graphs, Record
from ffba.io import image_alignment
from .utils.reference import load_reference


METHODS = ("omega", "vggt", "pi3")
SPLITS = {"train", "val", "test"}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=_unique_keys)


def _scene_splits(path):
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ValueError("Splits must map source-scene keys to train, val or test")
    assignments = payload.get("scene_assignments", payload)
    if not isinstance(assignments, dict) or not assignments:
        raise ValueError("The scene split mapping cannot be empty")
    for scene, split in assignments.items():
        if (not isinstance(scene, str) or not scene.strip()
                or not isinstance(split, str) or split not in SPLITS):
            raise ValueError(f"Invalid scene split: {scene!r}: {split!r}")
    return assignments


def _image_names(path):
    images = _read_json(path)
    if (not isinstance(images, list) or len(images) < 2
            or any(not isinstance(image, str) or not image for image in images)):
        raise ValueError(f"{path}: expected an ordered list of at least two image paths")
    names = [Path(image).name for image in images]
    resolved = [(path.parent / image).resolve() for image in images]
    if len(set(names)) != len(names) or len(set(resolved)) != len(images):
        raise ValueError(f"{path}: image names and files must be unique")
    return names


def build_manifest(scenes, splits, output, methods=METHODS):
    """Validate every requested item, then atomically create one JSONL file.

    Scene order follows ``scenes``, chunk order follows each ``scene.json``,
    and initializer order is always omega, vggt, pi3. IDs describe these new
    prepared samples; they do not recreate historical packed-store sample IDs.
    """
    output = Path(output).absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"Choose a new manifest path: {output} already exists")
    # Canonicalize the parent before computing relative paths. Resolving the
    # final component would follow an existing symlink instead of rejecting it.
    output = output.parent.resolve() / output.name
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError(f"Choose unique initializers from {', '.join(METHODS)}")
    methods = tuple(method for method in METHODS if method in methods)
    assignments = _scene_splits(Path(splits))
    if not scenes:
        raise ValueError("Supply at least one Step2 scene directory")

    rows, seen_scenes, seen_geometry = [], set(), set()
    for directory in scenes:
        directory = Path(directory).resolve()
        scene_path = directory / "scene.json"
        scene_data = _read_json(scene_path)
        if not isinstance(scene_data, dict):
            raise ValueError(f"{scene_path}: expected a scene object")
        scene = scene_data.get("scene")
        if not isinstance(scene, str) or not scene.strip():
            raise ValueError(f"{scene_path}: missing source-scene key")
        if scene in seen_scenes:
            raise ValueError(f"Source scene is listed more than once: {scene}")
        if scene not in assignments:
            raise ValueError(f"No train/val/test assignment for source scene: {scene}")
        seen_scenes.add(scene)
        chunks = scene_data.get("chunks")
        if (not isinstance(chunks, list) or not chunks
                or any(not isinstance(name, str) or not name or name in {".", ".."}
                       or "/" in name or "\\" in name for name in chunks)
                or len(set(chunks)) != len(chunks)):
            raise ValueError(f"{scene_path}: chunks must list unique directory names")

        for chunk in chunks:
            chunk_dir = directory / chunk
            identity = _read_json(chunk_dir / "chunk.json")
            if not isinstance(identity, dict) or identity.get("scene") != scene or identity.get("chunk") != chunk:
                raise ValueError(f"{chunk_dir}: chunk identity disagrees with scene.json")
            names = _image_names(chunk_dir / "images.json")
            reference = chunk_dir / "sparse_GT" / "gt_reference.pt"
            if os.path.lexists(reference):
                payload, _ = load_reference(reference)
                image_alignment(names, payload["image_names"])

            for method in methods:
                geometry = chunk_dir / f"sparse_{method}" / "geometry_init.pt"
                if not geometry.is_file():
                    raise FileNotFoundError(f"Missing Step4 output: {geometry}")
                resolved = geometry.resolve()
                if resolved in seen_geometry:
                    raise ValueError(f"Geometry file is listed more than once: {geometry}")
                seen_geometry.add(resolved)
                # Use the training loader in validation mode: a weak graph must
                # fail here, rather than being replaced by another training item.
                graph = Graphs([Record(method, geometry, None, None)], training=False)[0]
                if graph["image_names"] != names:
                    raise ValueError(f"{geometry}: camera order differs from images.json")
                row = {
                    "id": f"{scene}:{chunk}:{method}",
                    "scene": scene,
                    "split": assignments[scene],
                    "method": method,
                    "geometry": os.path.relpath(geometry, output.parent),
                }
                if reference.is_file():
                    row["reference"] = os.path.relpath(reference, output.parent)
                rows.append(row)

    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Scene and chunk keys produced duplicate sample IDs")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            staging = Path(stream.name)
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Hard-link publication is atomic and fails if another writer created
        # output during validation. Unlike replace(), it cannot overwrite inputs.
        os.link(staging, output)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", type=Path, required=True,
                        help="Step2 output directories containing scene.json")
    parser.add_argument("--splits", type=Path, required=True,
                        help="Scene-to-split JSON, or a JSON(.gz) with scene_assignments")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--output", type=Path, required=True, help="New training JSONL manifest")
    args = parser.parse_args()
    rows = build_manifest(args.scenes, args.splits, args.output, args.methods)
    print(f"Wrote {len(rows)} samples from {len(args.scenes)} source scenes to {args.output}")


if __name__ == "__main__":
    main()
