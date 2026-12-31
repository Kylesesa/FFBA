"""Step 3: build shared 2D tracks for one image set, independently of any GFM."""

import argparse
from pathlib import Path

import torch

from ffba.io import atomic_output
from .utils.images import load_tracking_images
from .utils.scene import ordered_images
from .utils.tracks import build_tracks


@torch.inference_mode()
def build_chunk_tracks(chunk, device="cuda"):
    chunk = Path(chunk)
    output = chunk / "tracks_aliked_lightglue" / "tracks.pt"
    if output.exists():
        raise FileExistsError(f"Tracks already exist: {output}")
    paths = ordered_images(image_list=chunk / "images.json")
    images, sizes = load_tracking_images(paths)
    device = torch.device(device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(42)
        measurement, visible = build_tracks(images, sizes, device)
        # Preserve the model-initialization RNG boundary when the stages run separately.
        rng = {"cpu": torch.get_rng_state()}
        if device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(device)
    payload = dict(M_t=measurement.cpu(), O_t=visible.cpu(), image_names=[p.name for p in paths],
                   original_sizes=sizes, coordinate_space="original_image_pixels", rng_state=rng)
    with atomic_output(output) as staging:
        torch.save(payload, staging)
    print(f"Step 3: {len(paths)} views, {measurement.shape[1]} tracks → {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk", type=Path, required=True, help="Step 2 image-set directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    build_chunk_tracks(args.chunk, args.device)


if __name__ == "__main__":
    main()
