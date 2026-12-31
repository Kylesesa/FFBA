"""Refine a single initialized sparse reconstruction with one FFBA forward pass."""

import argparse
from pathlib import Path

import torch

from data_preparation.utils.colmap import export_refined_model, load_geometry
from data_preparation.utils.reference import new_directory
from ffba import load_checkpoint
from ffba.io import atomic_output, geometry_inputs


@torch.no_grad()
def refine(model, graph, device):
    """Return a reloadable reconstruction with fixed observations and refined cameras."""
    device = torch.device(device)
    height, width = graph["image_size_hw"].tolist()
    mask = graph["O_t"].bool()
    supported = mask.sum(dim=0) >= 2
    if int(supported.sum()) < 10:
        raise ValueError("FFBA needs at least ten tracks observed in two or more views")
    # Singleton tracks do not constrain a multi-view update. Preserve their positions
    # and IDs in the returned reconstruction, but omit them from the network input.
    has_unsupported = not bool(supported.all())
    selection = supported if has_unsupported else slice(None)
    model_mask = mask[:, selection]
    pixels = graph["M_t"][:, selection]
    point_input = graph["S_init"][selection]
    layers = model(
        M_t=pixels.to(device), S_init=point_input.to(device),
        V_init=graph["V_init"].to(device), O_t=model_mask.to(device),
        K_init=graph["intrinsics"].to(device), H=height, W=width,
    )
    final = layers[-1]
    pose = final["V_pred"].detach().cpu()
    points = final["S_pred"].detach().cpu()
    intrinsics = final["K_pred"].detach().cpu()
    retained = final["active_mask"].detach().cpu().reshape(-1).bool()
    if retained.numel() != int(model_mask.sum()) or points.shape != point_input.shape:
        raise ValueError("FFBA output does not preserve the observation/track indexing")
    if not all(torch.isfinite(x).all() for x in (pose, points, intrinsics)):
        raise ValueError("Nonfinite refined geometry")
    if not torch.isfinite(final["confidence"]).all() or (intrinsics[:, [0, 1], [0, 1]] <= 0).any():
        raise ValueError("Invalid predicted confidence or focal length")
    if has_unsupported:
        all_points = graph["S_init"].clone()
        all_points[supported] = points
        points = all_points
        _, point_index = mask.nonzero(as_tuple=True)
        all_edges = torch.zeros(len(point_index), dtype=torch.bool)
        all_edges[supported[point_index]] = retained
        retained = all_edges
    # Retained is an edge mask in row-major order over true O_t entries.
    return {
        "image_names": graph["image_names"], "meta": {"export_image_sizes_hw": graph["image_sizes_hw"]},
        "tvecs": pose[:, :3], "qvecs": pose[:, [6, 3, 4, 5]], "intrinsics": intrinsics,
        "points3d": points, "M_t": graph["M_t"], "O_t": mask, "retained_edges": retained,
    }


@torch.inference_mode()
def refine_gfm(model, predictions, *, method, image_names, image_size, tracks, visibility,
               original_sizes=None, image_transforms=None):
    """Refine one GFM output batch using measured [V,P,2] tracks and [V,P] visibility.

    Use GFM pixels unless passing both original_sizes and image_transforms. In
    that case, supply original pixels and receive intrinsics in the same frame.
    """
    from data_preparation.step4_build_geometry import initialize_tracks
    from data_preparation.utils.models import decode_predictions

    device = next(model.parameters()).device
    with torch.autocast(device.type, enabled=False):
        decoded = decode_predictions(predictions, method, image_size)
        initial = initialize_tracks(decoded, image_names, image_size, tracks.to(device), visibility.to(device),
                                    original_sizes=original_sizes, image_transforms=image_transforms)
        return refine(model, geometry_inputs(initial), device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True, help="Geometry .pt or a COLMAP model directory")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "checkpoints" / "ffba_e999.pt",
                        help="FFBA weights (default: bundled ffba_e999.pt)")
    parser.add_argument("--output", type=Path, required=True, help="Refined geometry (.pt)")
    parser.add_argument("--export-colmap", type=Path, help="For COLMAP input, write a new text model directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.resolve() in (args.geometry.resolve(), args.checkpoint.resolve()):
        parser.error("Choose an output distinct from the input geometry and checkpoint")
    if args.geometry.is_dir() and args.output.exists():
        parser.error("Choose a new .pt output file for COLMAP inference")
    if args.export_colmap is not None:
        if not args.geometry.is_dir():
            parser.error("--export-colmap requires a COLMAP model directory as --geometry")
        directory = args.export_colmap.resolve()
        output = args.output.resolve()
        if directory.exists() or directory == output or directory in output.parents or output in directory.parents:
            parser.error("Choose a new COLMAP directory separate from the .pt output")
    initial, source = load_geometry(args.geometry)
    graph = geometry_inputs(initial)
    model = load_checkpoint(args.checkpoint, device=args.device)
    result = refine(model, graph, args.device)
    with atomic_output(args.output) as staging:
        torch.save(result, staging)
        if args.export_colmap is not None:
            with new_directory(args.export_colmap) as directory:
                export_refined_model(source, result, directory)
    retained = result["retained_edges"]
    print(f"Saved {args.output} ({len(result['image_names'])} views, {len(result['points3d'])} points, "
          f"{int(retained.sum())}/{len(retained)} retained observations)")


if __name__ == "__main__":
    main()
