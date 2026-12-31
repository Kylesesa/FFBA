"""Evaluate fixed-track projection and camera accuracy before and after refinement."""

import argparse
import json
from pathlib import Path

import torch

from data_preparation.utils.colmap import load_geometry
from ffba.io import atomic_output, geometry_inputs, image_alignment
from ffba.metrics import camera_metrics, projection_errors, projection_summary, rotations_wxyz
from ffba.pose import quat_to_mat


def _colmap_reference(path):
    """Read the registered cameras in image-ID order, as in the benchmark GT export."""
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(maxsplit=9)
            if len(parts) != 10:
                raise ValueError(f"Malformed COLMAP image record: {line}")
            image_id = int(parts[0])
            if image_id in records:
                raise ValueError(f"Duplicate COLMAP image ID: {image_id}")
            records[image_id] = (parts[9], [float(x) for x in parts[1:5]], [float(x) for x in parts[5:8]])
            if stream.readline() == "":
                raise ValueError("Missing COLMAP image observations line")
    if not records:
        raise ValueError("The reference contains no registered cameras")
    names, qvecs, tvecs = zip(*(records[i] for i in sorted(records)))
    return {"image_names": names, "qvecs": torch.tensor(qvecs), "tvecs": torch.tensor(tvecs)}


def load_reference(path, image_names):
    """Match poses one-to-one and preserve reference sequence order for adjacent RPE."""
    if path.is_dir():
        path = path / "images.txt"
    if path.suffix == ".pt":
        reference = torch.load(path, map_location="cpu", weights_only=True)
    elif path.name == "images.txt":
        reference = _colmap_reference(path)
    else:
        raise ValueError("Reference must be gt_reference.pt, images.txt, or a COLMAP text model directory")
    indices = image_alignment(image_names, reference["image_names"])
    order = indices.argsort()
    truth = indices[order]
    qvecs = torch.as_tensor(reference["qvecs"])
    tvecs = torch.as_tensor(reference["tvecs"])
    views = len(reference["image_names"])
    if qvecs.shape != (views, 4) or tvecs.shape != (views, 3):
        raise ValueError("Reference names, COLMAP quaternions, and translations must align")
    if not torch.isfinite(tvecs[truth]).all():
        raise ValueError("Reference translations must be finite")
    return order, rotations_wxyz(qvecs[truth]), tvecs[truth]


def evaluate(initial, prediction=None, reference=None):
    graph = geometry_inputs(initial)
    observed = graph["O_t"].bool()
    view, point = torch.where(observed)
    xy = graph["M_t"][view, point]
    sizes = graph["image_sizes_hw"]
    names = graph["image_names"]
    variants = {"initial": (initial, graph)}
    if prediction is not None:
        refined = geometry_inputs(prediction)
        if (names != refined["image_names"] or not torch.equal(observed, refined["O_t"].bool())
                or not torch.equal(sizes, refined["image_sizes_hw"])
                or not torch.equal(xy, refined["M_t"][view, point])):
            raise ValueError("Prediction does not match the initial image and observation identities")
        variants["refined"] = (prediction, refined)
    if prediction is None and "retained_edges" in initial:
        variants = {"refined": (initial, graph)}

    errors = {}
    result = {}
    gt = load_reference(reference, names) if reference else None
    for label, (payload, sample) in variants.items():
        # Match the original network decoder for refined poses. The input and GT
        # readers normalize COLMAP quaternions explicitly in float32.
        if label == "refined":
            rotation = quat_to_mat(sample["V_init"][:, 3:7])
        else:
            rotation = rotations_wxyz(torch.as_tensor(payload["qvecs"]))
        translation = torch.as_tensor(payload["tvecs"])
        errors[label] = projection_errors(rotation, translation, sample["intrinsics"], sample["S_init"],
                                          xy, view, point, sizes)
        result[label] = {}
        if gt is not None:
            order, gt_rotation, gt_translation = gt
            result[label]["camera"] = camera_metrics(rotation[order], translation[order], gt_rotation, gt_translation)

    # Use identical measured edges for both methods and disclose any undefined projections.
    all_edges = torch.ones(len(view), dtype=torch.bool)
    common = all_edges.clone()
    for distance, angle, _ in errors.values():
        common &= torch.isfinite(distance) & torch.isfinite(angle)
    subsets = {"all": all_edges}
    retained = (prediction if prediction is not None else initial).get("retained_edges")
    if retained is not None:
        retained = torch.as_tensor(retained)
        if retained.dtype != torch.bool or retained.shape != (len(view),):
            raise ValueError("retained_edges must be a boolean for every input observation, in row-major order")
        subsets["retained"] = retained
    for label, values in errors.items():
        result[label]["projection"] = {}
        for name, subset in subsets.items():
            result[label]["projection"][name] = projection_summary(values, subset, common)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True, help="Geometry .pt or a COLMAP model directory")
    parser.add_argument("--prediction", type=Path, help="Refined geometry to compare on the same tracks")
    parser.add_argument("--reference", type=Path, help="gt_reference.pt or COLMAP images.txt for camera metrics")
    parser.add_argument("--output", type=Path, help="Also save the JSON report to this file")
    args = parser.parse_args()
    inputs = [p for p in (args.geometry, args.prediction, args.reference) if p is not None]
    if args.reference is not None and args.reference.is_dir():
        inputs.append(args.reference / "images.txt")
    if args.output and args.output.resolve() in {p.resolve() for p in inputs}:
        parser.error("Choose a report file distinct from the inputs")
    if args.geometry.is_dir() and args.output and args.output.exists():
        parser.error("Choose a new report file for COLMAP evaluation")
    initial, _ = load_geometry(args.geometry)
    predicted = torch.load(args.prediction, map_location="cpu", weights_only=True) if args.prediction else None
    report = json.dumps(evaluate(initial, predicted, args.reference), indent=2, allow_nan=False)
    if args.output:
        with atomic_output(args.output) as staging:
            staging.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
