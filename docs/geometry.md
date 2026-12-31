# Input, output, and evaluation

## COLMAP models

Use [`infer.py --geometry`](../README.md#existing-colmap-model) for an **initial reconstruction**, not `--reference`. Give the directory of one registered model. The loader checks both directions of the image–point associations, preferring a complete binary model over text. It uses the supplied XYZ directly and never reads RGB or runs Step 4.

- **Cameras:** Use `PINHOLE` or `SIMPLE_PINHOLE`. For a distorted model, run [COLMAP image undistortion](https://colmap.github.io/cli.html) first. Use the resulting sparse model and the corresponding undistorted images downstream.
- **Tracks:** Each 3D point must have at most one observation per image. At least ten points must each have two or more observations. A point cloud or poses alone are insufficient. Tensors are ordered by ascending image and point IDs. The dense track arrays scale as views × points; use a model that fits in memory.
- **Export:** `--export-colmap` writes `cameras.txt`, `images.txt` and `points3D.txt` to a new directory. It preserves image and point IDs, names, colors, keypoint indices, and track links. Each image gets its own `PINHOLE` camera because focal lengths can change independently. Point errors are recomputed in pixels. The export keeps all input observations; `retained_edges` lives in the `.pt` result. Rig constraints are not modeled.

## GFM integration

Call [`refine_gfm`](../infer.py) after your existing model in inference mode. Use its raw tensor dictionary, **before** removing the batch dimension. For one scene with `V` images, `P` tracks and a GFM input of shape `[1,V,3,H,W]`:

| Method | Forward call | Outputs used |
| --- | --- | --- |
| `vggt` | `predictions = vggt(images)` | `pose_enc`, `world_points`, `world_points_conf` |
| `pi3` | `predictions = pi3x(imgs=images)` | `camera_poses`, `local_points`, `depth_conf` or `conf` |
| `omega` | `predictions = omega(images[0])` | `pose_enc`, `depth`, `depth_conf` |

The [adapters](../data_preparation/utils/models.py) decode world-to-camera poses and intrinsics. The `pi3` RGB pipeline uses **Pi3X (image-only)**. Its adapter fits focal lengths and depth offsets from local points and uses the first camera as the world frame. Do not invert the input poses yourself.

If your application already runs [Pi3](https://github.com/yyfz/Pi3), use the same `method="pi3"` adapter with batched `camera_poses`, `local_points`, and `conf` tensors. This reuses predictions, not Pi3 weights in the Pi3X model.

### Tracks in GFM pixels

Provide finite `xy[V,P,2]` coordinates and binary `visible[V,P]` in the same view order as `images`. Column `p` must refer to the same physical point in every view. Mark missing entries with `False` and use finite placeholders. Do not create observations by projecting the model's own 3D predictions.

For example, if your VGGT has the tracking head enabled, you can use its tracks. Here `queries` contains first-view pixel coordinates of shape `[1,P,2]`. The visibility threshold below is an example for this tracker, not the FFBA confidence threshold.

```python
import torch
from ffba import load_checkpoint
from infer import refine_gfm

ffba = load_checkpoint("checkpoints/ffba_e999.pt", device=images.device)
with torch.inference_mode():
    predictions = vggt(images, query_points=queries)
xy = predictions["track"][0]
visible = predictions["vis"][0] > 0.5
refined = refine_gfm(
    ffba, predictions, method="vggt",
    image_names=names, image_size=images.shape[-2:],
    tracks=xy, visibility=visible,
)
```

`refine_gfm` uses the same [point initialization and filtering](../data_preparation/README.md#step-4-build-initial-geometry) as Step 4. Track columns that fail initialization are discarded before FFBA. The returned tracks, mask, and points refer to the surviving columns, not the raw tracker indices.

### Tracks in original image pixels

[Step 3](../data_preparation/README.md#step-3-build-tracks) saves tracks in **source pixels**. If you use these with a GFM, keep the resize, crop, and padding transforms from preprocessing. The following example uses an already loaded Pi3X model in evaluation mode and the same image set as Step 3.

```python
from pathlib import Path
import torch
from data_preparation.utils.images import load_model_images
from data_preparation.utils.scene import ordered_images
from ffba import load_checkpoint
from infer import refine_gfm

chunk = Path("prepared/scene01/chunk000")
paths = ordered_images(image_list=chunk / "images.json")
obs = torch.load(chunk / "tracks_aliked_lightglue/tracks.pt",
                 map_location="cpu", weights_only=True)
images, sizes, transforms = load_model_images(paths, "pi3")
assert [p.name for p in paths] == obs["image_names"]
assert sizes == [tuple(size) for size in obs["original_sizes"]]

device = next(pi3x.parameters()).device
ffba = load_checkpoint("checkpoints/ffba_e999.pt", device=device)
with torch.inference_mode():
    predictions = pi3x(imgs=images[None].to(device))
refined = refine_gfm(
    ffba, predictions, method="pi3",
    image_names=obs["image_names"], image_size=images.shape[-2:],
    tracks=obs["M_t"], visibility=obs["O_t"],
    original_sizes=sizes, image_transforms=transforms,
)
torch.save(refined, "refined.pt")
```

The adapter maps the tracks into the model canvas, masks observations outside each view's `content_box`, and restores tracks and intrinsics to source pixels. If you already ran your GFM, reuse its predictions and the transforms from **that exact preprocessing**. Do not apply the transforms twice.

## From cameras, tracks and point maps

If you already have cameras and tracks, save the following dictionary with `torch.save`. This path requires only the core dependencies.

| Field | Shape or type | Convention |
| --- | --- | --- |
| `qvecs`, `tvecs` | `[V,4]`, `[V,3]` | Scalar-first `(w,x,y,z)`, world to camera, `X_cam = R @ X_world + t` |
| `intrinsics` | `[V,3,3]` | Zero-skew pinhole K: `[[fx,0,cx],[0,fy,cy],[0,0,1]]`, with positive focal lengths in frontend pixels |
| `M_t`, `O_t` | `[V,P,2]`, `[V,P]` | Finite pixel `(x,y)` and binary visibility, with a common column for each track |
| `image_names`, `image_size` | List of V unique names, `(H,W)` | Camera order and shared frontend canvas |
| `pointmaps`, `point_conf` | `[V,H,W,3]`, `[V,H,W]` | Optional world-space XYZ maps and optional per-pixel confidence |
| `original_sizes`, `image_transforms` | V pairs and V dictionaries | Optional paired fields for restoring original image coordinates |

```bash
python -m data_preparation.step4_build_geometry \
  --input scene/frontend.pt --output scene/geometry_init.pt
```

Each transform stores `scale_x_to_ff`, `scale_y_to_ff`, `pad_left_to_ff` and `pad_top_to_ff`. For example, `x_ff = scale_x_to_ff * x_original + pad_left_to_ff`. Without these fields the output stays in the supplied canvas frame.

Point-map sampling uses bilinear interpolation and a confidence threshold of 0.3, falling back to uniform visible-view weights when none qualify. DLT groups tracks of equal visibility count and solves up to 4,096 systems per economy SVD batch. Step 4 exports `points3d`, `M_t`, `O_t`, the cameras, and per-view image sizes.

## FFBA input and output

Pass `geometry_init.pt` to `infer.py`. If you already have world-space `points3d` of shape `[P,3]`, supply them with the cameras, tracks and image names above. Use `image_size` for a shared canvas or `meta["export_image_sizes_hw"]` of shape `[V,2]` for per-view sizes. Observations and intrinsics must use the same pixel coordinates. FFBA needs at least two views and ten tracks visible in two or more views.

`infer.py` returns a reloadable geometry dictionary with refined `qvecs`, `tvecs`, `intrinsics`, and `points3d`. It preserves the original image order and 2D observations. `retained_edges` is a boolean observation mask aligned with `torch.where(O_t)` in view-major order; it selects observation edges rather than removing 3D points.

## Evaluation

```bash
python evaluate.py --geometry scene/geometry_init.pt --prediction scene/refined.pt \
  --reference scene/sparse_GT/gt_reference.pt --output scene/metrics.json
```

For camera ground truth, pass an FFBA reference containing `image_names`, `qvecs` and `tvecs`, a COLMAP text-model `images.txt`, or its containing directory. Images are matched by name. Relative pose error follows the reference sequence, so image order matters. Omit `--reference` to evaluate projection alone.

| Output | Definition |
| --- | --- |
| `pixel_mae_le1024` | Mean Euclidean reprojection distance, scaled to a 1,024-pixel long edge separately for each view |
| `angular_mean_deg` | Mean angle between the measured ray and predicted camera-space point, in degrees |
| `ate_sim3_rmse` | Camera-center RMSE after a similarity alignment to the reference trajectory, in reference units |
| `rpe_trans_rmse`, `rpe_rot_deg` | Adjacent-pair translation RMSE in reference units and mean rotation error in degrees |
| `auc@1`, `auc@3`, `auc@5` | Relative-pose AUC in percent at each angular threshold, using the larger of rotation and translation-direction errors |

Use the **all** block to compare initial and refined geometry on the same input edges. The **retained** block applies the final FFBA mask to both geometries. Both summaries use their common finite projections. The JSON records the input, per-method valid and common valid edge counts and the number with nonpositive depth. Finite projections at negative depth count toward the error. Relative-pose AUC also reports how many pairs have a defined translation direction in both trajectories.
