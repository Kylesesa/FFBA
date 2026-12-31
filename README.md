<h1 align="center">FFBA: Feed-Forward Bundle Adjustment</h1>

<p align="center">
  <a href="https://github.com/Kylesesa">Kaicheng Xu</a>, Tao Wang, He Liu, Yi Jin, Yidong Li, Haibin Ling<br>
  <strong>ICLR 2027</strong> · <a href="https://openreview.net/forum?id=3tZGsfqG0F">OpenReview</a>
</p>

<h3 align="center">FFBA jointly refines camera poses, per-view focal lengths,<br> and sparse 3D points in one forward pass.</h3>

<p align="center">
  <a href="#framework">Framework</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#existing-colmap-model">COLMAP</a> ·
  <a href="#ffba-as-a-gfm-backend">GFM Integration</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#training">Training</a> ·
  <a href="#release-note-and-contact">Contact</a>
</p>

![VGGT and FFBA camera trajectories and pose errors on Meetingroom and Caterpillar](assets/scenes.webp)

**Fig. 1. Camera poses on [Tanks and Temples](https://www.tanksandtemples.org/license/).** FFBA reduces VGGT’s median relative pose error by **25.6%** on Meetingroom (371 views) and **20.7%** on Caterpillar (383 views). White rings mark the same camera in both reconstructions. Cooler colors indicate smaller errors.

---

<table align="left">
  <tr>
    <td width="382" valign="top">
      <a href="assets/refinement.webp"><img src="assets/refinement.webp" alt="The camera rotates around a patch of the mat to reveal the thickness of the point cloud." width="100%"></a><br>
      <strong>Fig. 2. Sparse geometry on <a href="https://github.com/GAP-LAB-CUHK-SZ/MVImgNet#license">MVImgNet</a>.</strong> The same 175 points on the mat form two layers with VGGT-Ω and one thin band after FFBA.
    </td>
  </tr>
</table>

<table align="right">
  <tr>
    <td width="382" valign="top">
      <a href="assets/mvs.webp"><img src="assets/mvs.webp" alt="The view zooms in on a painting to compare two MVS reconstructions with the reference scan." width="100%"></a><br>
      <strong>Fig. 3. Multi-view stereo on <a href="https://scannetpp.mlsg.cit.tum.de/scannetpp/">ScanNet++</a>.</strong> We reconstruct the painting from eight images using VGGT cameras before and after FFBA.
    </td>
  </tr>
</table>

<br clear="both">

## Framework

[![The FFBA network takes initial cameras, sparse points and fixed 2D tracks and updates the geometry through a sequence of graph layers.](assets/overview.png)](assets/overview.png)

**Fig. 4. FFBA framework.** At inference, the network takes initial cameras, sparse 3D points, and 2D tracks. The loss and backpropagation paths are used only during training.

Our [graph optimization network](ffba/model.py) builds on the heterogeneous graph in [GASfM](https://github.com/lucasbrynte/gasfm). Each 2D observation connects a camera to a 3D point, and a global node gathers information across the scene.

GASfM reconstructs a scene from tracks. FFBA starts from an existing reconstruction and **keeps the measured 2D coordinates fixed**. At each layer, it recomputes reprojection errors, estimates which observations to trust, and updates the cameras and 3D points.

## Installation

For an existing COLMAP model or prepared geometry, you only need PyTorch and NumPy. Run these commands from the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 numpy==1.26.4
```

Starting from RGB images or GFM predictions? Install Git and run `pip install -r requirements.txt` as well.

## Inference

Pretrained weights are not included in this source release. Place an FFBA checkpoint at `checkpoints/ffba_e999.pt` or pass `--checkpoint path/to/model.pt` to `infer.py`.

Start with [COLMAP](#existing-colmap-model), [GFM predictions](#ffba-as-a-gfm-backend), or [RGB or prepared geometry](#from-rgb-or-prepared-geometry). Each path returns [refined cameras, sparse points, 2D tracks, and an observation mask](docs/geometry.md#ffba-input-and-output).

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
chunk=prepared/scene01/chunk000
src="$chunk/sparse_vggt"
python infer.py \
  --geometry "$src/geometry_init.pt" \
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

Use the same `--geometry` as in inference. The `projection.all` block compares the initial and refined geometry on the same observations. Add `--reference path/to/images.txt` for [camera metrics](docs/geometry.md#evaluation).

## Datasets

We built **908,115 sparse reconstruction samples** from 302,705 image sets across seven datasets. Each sample pairs an initial reconstruction with the 2D observations used to refine it.

### One image set, three initializations

Most reconstruction datasets provide images and reference geometry. For refinement, we also need examples of the errors different models make. We run three models on each image set and pair their predictions with a common set of 2D tracks. FFBA learns from reprojection errors without using ground-truth poses.

<p align="center">
  <a href="assets/samples.png"><img src="assets/samples.png" width="500" alt="The same set of images produces three samples by pairing shared tracks with three different geometry estimates."></a>
</p>

**Fig. 5. How we build a sample.** One image set gives us three samples, initialized by VGGT, π³, and VGGT-Ω. The RGB pipeline in this repository uses Pi3X for the π³ branch.

We split long sequences into image sets of **2–96 views**. For each set, we build tracks once, independently of the GFMs. Each track links measurements of the same scene point across several images.

[![Features are matched across selected views, verified geometrically and merged into tracks.](assets/tracks.png)](assets/tracks.png)

**Fig. 6. Multi-view track construction.** We extract ALIKED features, select image pairs using temporal proximity and image retrieval, match them with LightGlue, and verify the matches with MAGSAC++ before merging them into tracks.

For each track, we compare two ways to initialize its 3D point: triangulation from the predicted cameras and a confidence-weighted estimate from the point maps. We filter inconsistent observations for each model separately, so the final sets of observations can differ even though the tracks come from the same matches.

The [preparation pipeline](data_preparation/README.md) saves camera poses, intrinsics, sparse 3D points, and 2D observations in [FFBA and COLMAP formats](data_preparation/README.md#step-4-build-initial-geometry).

### Dataset access and splits

The counts below cover the scenes used in our paper. Select a dataset name for its official download or access instructions. The split files contain scene assignments and validation IDs, not images or reconstructions.

**Training, validation, and in-domain testing.** We assign approximately 98% of source scenes to training, 1% to validation, and 1% to testing. All image sets and initializations from a scene stay in the same split.

| Dataset | Scenes | Image sets | Samples |
| --- | ---: | ---: | ---: |
| [DL3DV-10K](https://github.com/DL3DV-10K/Dataset#download-instructions) | 9,802 | 95,965 | 287,895 |
| [MVImgNet](https://github.com/GAP-LAB-CUHK-SZ/MVImgNet#mvimgnet) | 170,679 | 170,679 | 512,037 |
| [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) | 993 | 35,868 | 107,604 |
| **Total** | **181,474** | **302,512** | **907,536** |

Download the scene splits (JSON.gz): [DL3DV-10K](https://raw.githubusercontent.com/Kylesesa/FFBA/main/configs/splits/dl3dv10k_split.json.gz) · [MVImgNet](https://raw.githubusercontent.com/Kylesesa/FFBA/main/configs/splits/mvimgnet_split.json.gz) · [ScanNet++](https://raw.githubusercontent.com/Kylesesa/FFBA/main/configs/splits/scannetpp_split.json.gz)

**Cross-domain testing only.** These scenes are held out from both training and validation.

| Dataset | Scenes | Image sets | Samples |
| --- | ---: | ---: | ---: |
| [ETH3D](https://www.eth3d.net/datasets) | 25 | 26 | 78 |
| [LLFF](https://github.com/bmild/nerf#replicating-the-paper-results) | 8 | 8 | 24 |
| [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) | 9 | 55 | 165 |
| [Tanks and Temples](https://www.tanksandtemples.org/download/) | 7 | 104 | 312 |
| **Total** | **49** | **193** | **579** |

**Preparing the data.** Once you have the images, follow the [data preparation guide](data_preparation/README.md). To reuse our splits, set `--scene-key` to the source scene ID in the [split file](configs/splits/), then pass that file to `build_manifest` with `--splits`.

## Training

Follow the [training guide](docs/training.md) to prepare `dataset.json` from your sparse reconstructions. To start a short training run:

```bash
python train.py --data dataset.json \
  --output runs/custom --epochs 10
```

## License

The FFBA code, pretrained weights, and scene splits are for **non-commercial research and education only**. See [LICENSE](LICENSE) for the terms and third-party notices.

## Acknowledgements

We thank the authors of [GASfM](https://github.com/lucasbrynte/gasfm), [VGGT](https://github.com/facebookresearch/vggt), [VGGT-Ω](https://github.com/facebookresearch/vggt-omega), [Pi3](https://github.com/yyfz/Pi3), [LightGlue / ALIKED](https://github.com/cvg/LightGlue), and [PyTorch3D](https://github.com/facebookresearch/pytorch3d) for sharing their work.

## Release note and contact

OpenAI Codex helped us organize and release this code. We also used Codex to create the demos from our existing model weights and geometric reconstruction results.

For now, we provide the data preparation code and scene splits. We will contact the dataset owners as soon as possible and will only consider releasing the full training data, including precomputed sparse reconstructions, once we have their permission.

Questions or feedback? Please [open an issue](https://github.com/Kylesesa/FFBA/issues) or email [Kaicheng Xu](mailto:Kylesesa@gmail.com).
