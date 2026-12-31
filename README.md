<h1 align="center">FFBA: Feed-Forward Bundle Adjustment</h1>

<p align="center">
  <a href="https://github.com/Kylesesa">Kaicheng Xu</a>, Tao Wang, He Liu, Yi Jin, Yidong Li, Haibin Ling<br>
  <strong>ICLR 2027</strong>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=3tZGsfqG0F">OpenReview</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#existing-colmap-model">COLMAP</a> ·
  <a href="#ffba-as-a-gfm-backend">GFM Integration</a> ·
  <a href="#training">Training</a>
</p>

**FFBA** jointly refines camera poses, per-view focal lengths, and sparse 3D points in **one forward pass**.

![VGGT and FFBA reconstructions and camera pose errors on Meetingroom and Caterpillar](assets/scenes.webp)

**Camera poses · [Tanks and Temples](https://www.tanksandtemples.org/license/).** FFBA reduces median relative pose error over VGGT by **25.6%** on Meetingroom (371 views) and **20.7%** on Caterpillar (383 views). Cooler colors indicate lower error. White rings mark the same camera.

![The reconstruction zooms in on a mat and rotates to show the same points from the side](assets/refinement.webp)

**Sparse geometry · [MVImgNet](https://github.com/GAP-LAB-CUHK-SZ/MVImgNet#license).** The same 175 points on the mat form two layers with VGGT-Ω and a single thin band after FFBA.

![A room reconstruction zooms in on a painting to compare sparse points and MVS with a reference scan](assets/mvs.webp)

**Downstream MVS · [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/).** We run multi-view stereo on the same eight images using VGGT geometry and FFBA-refined geometry.

## Overview

[![FFBA architecture: multi-view tracks and initial geometry form a heterogeneous graph, followed by geometric graph aggregation layers](assets/overview.png)](assets/overview.png)

FFBA takes **initial cameras, sparse 3D points, and fixed 2D tracks**. Each observation links a camera to a point in a [geometry-conditioned graph](ffba/model.py). At each layer, the network recomputes reprojection residuals, masks unreliable observations, and updates the cameras and points. The loss and backpropagation paths shown above are used only during training.

## Installation

Run from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 numpy==1.26.4
```

For RGB or GFM inputs, also run `pip install -r requirements.txt` with Git installed.

## Inference

Pretrained weights are not included in this source release. Place an FFBA checkpoint at `checkpoints/ffba_e999.pt` or pass `--checkpoint path/to/model.pt` to `infer.py`.

All paths return [refined cameras, sparse points, fixed 2D tracks, and an observation mask](docs/geometry.md#ffba-input-and-output).

### Existing COLMAP model

Pass the directory containing `cameras`, `images`, and `points3D` (`.bin` or `.txt`). FFBA reuses the registered views, 3D points, and measured tracks. No RGB images, matching, or triangulation are needed.

```bash
python infer.py \
  --geometry scene/sparse/0 \
  --output results/refined.pt \
  --export-colmap results/sparse/0
```

Use an undistorted `PINHOLE` or `SIMPLE_PINHOLE` model with at least ten tracks seen in two or more views. The optional [COLMAP export](docs/geometry.md#colmap-models) writes a new text model with one camera per view. The input model stays unchanged.

### FFBA as a GFM backend

Pass the output of a geometry foundation model (GFM) such as **VGGT** or **Pi3X** directly to FFBA. Keep the batch dimension for **one scene**. Supply measured 2D tracks `xy[V,P,2]` and a binary mask `visible[V,P]` in the same view order and pixel coordinates as the GFM input.

```python
from ffba import load_checkpoint
from infer import refine_gfm

# predictions = vggt(images)
ffba = load_checkpoint(
    "checkpoints/ffba_e999.pt",
    device=images.device,
)
refined = refine_gfm(
    ffba, predictions, method="vggt",
    image_names=names,
    image_size=images.shape[-2:],
    tracks=xy, visibility=visible,
)
```

Use `method="pi3"` for Pi3/Pi3X predictions or `"omega"` for VGGT-Ω. Dense point maps alone do not provide correspondences. Use your tracker or [build tracks with ALIKED and LightGlue](data_preparation/README.md#step-3-build-tracks). See the [VGGT and Pi3X examples](docs/geometry.md#gfm-integration) for handling resizing and original-image coordinates.

### From RGB or prepared geometry

For raw images, [run the preparation pipeline](data_preparation/README.md#run-the-pipeline) first. If you have `geometry_init.pt`, pass it directly:

```bash
init=prepared/scene01/chunk000/sparse_vggt
python infer.py \
  --geometry "$init/geometry_init.pt" \
  --output results/vggt.pt
```

With custom camera and track tensors, [initialize sparse points directly](docs/geometry.md#from-cameras-tracks-and-point-maps).

## Evaluation

```bash
python evaluate.py \
  --geometry scene/sparse/0 \
  --prediction results/refined.pt \
  --output results/metrics.json
```

Use the same `--geometry` as in inference. Compare `projection.all` on matched observations. Add `--reference path/to/images.txt` for [camera metrics](docs/geometry.md#evaluation).

## Training

We provide [preprocessing code](data_preparation/README.md) and [scene splits](configs/splits/) for DL3DV-10K, MVImgNet, and ScanNet++. Obtain images from the original providers. We do not distribute precomputed sparse reconstructions.

FFBA learns from confidence-weighted reprojection errors without ground-truth poses. Follow the [training guide](docs/training.md) to prepare `dataset.json`, then run:

```bash
python train.py --data dataset.json \
  --output runs/custom --epochs 10
```

## License

The FFBA code, pretrained weights, and scene splits are for **non-commercial research and education only**. See [LICENSE](LICENSE) for the terms and third-party notices.

## Acknowledgements

We build on [VGGT](https://github.com/facebookresearch/vggt), [VGGT-Ω](https://github.com/facebookresearch/vggt-omega), [Pi3](https://github.com/yyfz/Pi3), [LightGlue / ALIKED](https://github.com/cvg/LightGlue), and [PyTorch3D](https://github.com/facebookresearch/pytorch3d).
