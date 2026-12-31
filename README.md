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
  <a href="#acknowledgements">Acknowledgements</a>
</p>

<p align="center">
  <a href="assets/scenes.webp"><img src="assets/scenes.webp" width="100%" alt="VGGT camera trajectories and pose errors before and after FFBA on Meetingroom and Caterpillar."></a>
</p>

**Fig. 1. Camera poses on [Tanks and Temples](https://www.tanksandtemples.org/license/).** FFBA reduces VGGT’s median relative pose error by **25.6%** on Meetingroom (371 views) and **20.7%** on Caterpillar (383 views). White rings mark the same camera in both reconstructions. Cooler colors indicate smaller errors.

---

<p align="center">
  <ruby><ruby><strong>Fig. 2. Sparse points on <a href="https://github.com/GAP-LAB-CUHK-SZ/MVImgNet#license">MVImgNet</a></strong><rt>
    <a href="assets/refinement.webp" title="The same 175 points on the mat form two layers with VGGT-Ω and one thin band after FFBA."><picture>
      <source media="(min-width: 768px)" srcset="assets/refinement.webp" width="47%">
      <img src="assets/refinement.webp" width="94%" alt="A side view of the mat shows the same 175 points in two layers with VGGT-Ω and one thin band after FFBA.">
    </picture></a>
  </rt></ruby><rt>&nbsp;</rt></ruby>
  &ensp;
  <ruby><ruby><strong>Fig. 3. MVS on <a href="https://scannetpp.mlsg.cit.tum.de/scannetpp/">ScanNet++</a></strong><rt>
    <a href="assets/mvs.webp" title="We reconstruct the painting from the same eight images using VGGT cameras before and after FFBA."><picture>
      <source media="(min-width: 768px)" srcset="assets/mvs.webp" width="47%">
      <img src="assets/mvs.webp" width="94%" alt="Multi-view stereo reconstruction of a painting from eight images with VGGT cameras before and after FFBA, alongside a reference scan.">
    </picture></a>
  </rt></ruby><rt>&nbsp;</rt></ruby>
</p>

## Framework

[![The FFBA network takes initial cameras, sparse points and fixed 2D tracks and updates the geometry through a sequence of graph layers.](assets/overview.png)](assets/overview.png)

**Fig. 4. FFBA framework.** At inference, the network takes initial cameras, sparse 3D points, and 2D tracks. The loss and backpropagation paths are used only during training.

Our [geometry-conditioned graph network (GCGN)](ffba/model.py) adopts the heterogeneous graph structure of [GASfM](https://github.com/lucasbrynte/gasfm). Each observation node links a camera to a 3D point. A global node gathers information across the scene.

Each **geometric graph aggregation (GGA)** layer uses the current reprojection errors to update observation features, filters unreliable observations, and refines camera poses, focal lengths, and 3D points. The measured 2D coordinates stay fixed throughout.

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

Pass the output of a geometric foundation model (GFM) such as **VGGT** or **Pi3X** directly to FFBA. Keep the batch dimension for **one scene**. Supply measured 2D tracks `xy[V,P,2]` and a binary mask `visible[V,P]` in the same view order and pixel coordinates as the GFM input.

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

Our **multi-GFM dataset** contains **908,115 samples** from **302,705 image sets** across seven datasets. Each sample consists of initial camera poses and intrinsics, sparse 3D points, and their 2D observations.

<p align="center">
  <a href="assets/samples.png"><img src="assets/samples.png" width="500" alt="Shared multi-view tracks and three different geometry predictions yield three samples from one image set."></a>
</p>

**Fig. 5. One image set, three samples.** We build multi-view tracks once for each set of 2–96 images and pair them with the geometry predicted by VGGT, π³, and VGGT-Ω. The RGB pipeline uses Pi3X for the π³ branch.

We split DL3DV-10K, MVImgNet, and ScanNet++ by **source scene** (about 98% training, 1% validation, 1% testing). We use the other four datasets only for cross-domain testing.

| Dataset | Scenes | Image sets | Samples |
| --- | ---: | ---: | ---: |
| [DL3DV-10K](https://github.com/DL3DV-10K/Dataset#download-instructions) ([splits](https://raw.githubusercontent.com/Kylesesa/FFBA/main/configs/splits/dl3dv10k_split.json.gz)) | 9,802 | 95,965 | 287,895 |
| [MVImgNet](https://github.com/GAP-LAB-CUHK-SZ/MVImgNet#mvimgnet) ([splits](https://raw.githubusercontent.com/Kylesesa/FFBA/main/configs/splits/mvimgnet_split.json.gz)) | 170,679 | 170,679 | 512,037 |
| [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) ([splits](https://raw.githubusercontent.com/Kylesesa/FFBA/main/configs/splits/scannetpp_split.json.gz)) | 993 | 35,868 | 107,604 |
| [ETH3D](https://www.eth3d.net/datasets) | 25 | 26 | 78 |
| [LLFF](https://github.com/bmild/nerf#replicating-the-paper-results) | 8 | 8 | 24 |
| [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) | 9 | 55 | 165 |
| [Tanks and Temples](https://www.tanksandtemples.org/download/) | 7 | 104 | 312 |

Follow the dataset links to obtain the images, then use our [preparation guide](data_preparation/README.md) and scene splits to build samples. We will seek permission from the dataset owners before considering a release of the full training data, including the precomputed sparse reconstructions.

## Training

Follow the [training guide](docs/training.md) to prepare `dataset.json` from your sparse reconstructions. To start a short training run:

```bash
python train.py --data dataset.json \
  --output runs/custom --epochs 10
```

## License

The FFBA code, pretrained weights, and scene splits are for **non-commercial research and education only**. See [LICENSE](LICENSE) for the terms and third-party notices.

## Acknowledgements

We thank the teams behind the seven [datasets](#datasets) and the following projects for sharing their work:

- **Graph design:** [GASfM](https://github.com/lucasbrynte/gasfm), [GAT](https://github.com/PetarV-/GAT), and [GATv2](https://github.com/tech-srl/how_attentive_are_gats).
- **Initial geometry:** [VGGT](https://github.com/facebookresearch/vggt), [π³ and Pi3X](https://github.com/yyfz/Pi3), and [VGGT-Ω](https://github.com/facebookresearch/vggt-omega).
- **Multi-view tracks:** [ALIKED](https://github.com/Shiaoming/ALIKED), [LightGlue](https://github.com/cvg/LightGlue), [MAGSAC++](https://github.com/danini/magsac), and [track merging by Moulon and Monasse](https://github.com/openMVG/openMVG/blob/develop/docs/sphinx/rst/openMVG/tracks/tracks.rst).
- **Baselines:** classical BA in [COLMAP / PyCOLMAP](https://github.com/colmap/colmap) and [EPO](https://github.com/mattiadurso/EPO).
- **Additional experiments:** [MapAnything](https://github.com/facebookresearch/map-anything) and [DA3-Large](https://github.com/ByteDance-Seed/Depth-Anything-3) for unseen initializations, and [SALAD](https://github.com/serizba/salad) for image retrieval.
- **Implementation:** [PyTorch](https://github.com/pytorch/pytorch), [PyTorch3D](https://github.com/facebookresearch/pytorch3d), and [OpenCV](https://github.com/opencv/opencv).

<details>
<summary>Related work cited in the paper</summary>

- **Geometry and bundle adjustment:** [Multiple View Geometry](https://robots.ox.ac.uk/~vgg/hzbook/) and [Bundle Adjustment — A Modern Synthesis](https://doi.org/10.1007/3-540-44480-7_21).
- **Feed-forward reconstruction:** [DUSt3R](https://github.com/naver/dust3r), [MASt3R](https://github.com/naver/mast3r), [Fast3R](https://github.com/facebookresearch/fast3r), and [CUT3R](https://github.com/CUT3R/CUT3R).
- **Structure from motion:** [Photo Tourism](https://phototour.cs.washington.edu/), [GLOMAP](https://github.com/colmap/glomap), [GLUEMAP](https://github.com/colmap/gluemap), [VGGSfM](https://github.com/facebookresearch/vggsfm), [PixSfM](https://github.com/cvg/pixel-perfect-sfm), and [MASt3R-SfM](https://arxiv.org/abs/2409.19152).
- **Bundle adjustment and refinement:** [RootBA](https://github.com/NikolausDemmel/rootba), [Power BA](https://arxiv.org/abs/2204.12834), [Matrix-Free Shared Intrinsics BA](https://doi.org/10.1109/CVPR52734.2025.02516), [BA-Net](https://arxiv.org/abs/1806.04807), [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM), and [GGPT](https://github.com/ChenYutongTHU/GGPT).
- **Training and evaluation:** [Kendall and Gal’s work on uncertainty](https://arxiv.org/abs/1703.04977), [AdamW](https://arxiv.org/abs/1711.05101), [Umeyama alignment](https://doi.org/10.1109/34.88573), [trajectory metrics](https://jsturm.de/publications/data/sturm12iros.pdf), and [SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork).

</details>

We used OpenAI Codex to organize the code for release and visualize reconstructions from our trained FFBA model.

**Contact:** [GitHub Issues](https://github.com/Kylesesa/FFBA/issues) · [Kylesesa@gmail.com](mailto:Kylesesa@gmail.com)
