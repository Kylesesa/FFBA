"""Step 1: validate an existing scene reference without modifying the source data."""

import argparse
from pathlib import Path

import torch

from .utils.colmap import write_model
from .utils.reference import load_reference, new_directory, write_json


def prepare_reference(reference, output):
    """Copy validated poses and, when available, a full COLMAP model to a new directory."""
    payload, model = load_reference(reference)
    output = Path(output).expanduser().absolute()
    output = output.parent.resolve() / output.name
    with new_directory(output) as staging:
        torch.save(payload, staging / "gt_reference.pt")
        if model is not None:
            write_model(model, staging)
        write_json(staging / "reference.json", {
            "image_names": payload["image_names"], "views": len(payload["image_names"]),
            "full_colmap_model": model is not None,
            "reference_type": payload["meta"]["reference_type"],
            "is_metric_true_gt": payload["meta"]["is_metric_true_gt"],
        })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path,
                        help="COLMAP model/scene directory or gt_reference.pt")
    parser.add_argument("--output", required=True, type=Path, help="New reference directory")
    args = parser.parse_args()
    try:
        output = prepare_reference(args.reference, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved scene reference to {output}")


if __name__ == "__main__":
    main()
