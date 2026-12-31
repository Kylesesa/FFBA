# Data preparation

This directory prepares sparse geometry for FFBA. The four steps separate reference poses, image-set construction, shared feature tracks, and initializer-specific geometry.

Already have a reconstruction? [Refine it directly](../README.md#existing-colmap-model) with `--geometry`. Step 1 imports reference poses for evaluation, not the initial geometry for FFBA.

| Step | Purpose | Input |
| --- | --- | --- |
| 1 | Import optional reference cameras | Existing COLMAP reconstruction or reference tensors |
| 2 | Split a source scene into image sets | Ordered RGB images and optional reference cameras |
| 3 | Build shared multi-view tracks | One image set |
| 4 | Estimate initial cameras and sparse 3D points | The same image set, its tracks, and a GFM checkpoint |

## Pretrained models

Install the [full requirements](../README.md#installation) and download the weights for one initializer. ALIKED and LightGlue download their weights on first use.

| `--method` | Initializer | Weights |
| --- | --- | --- |
| `vggt` | VGGT-1B | [model.pt](https://huggingface.co/facebook/VGGT-1B/blob/main/model.pt) |
| `omega` | VGGT-Ω 1B, 512 | [vggt_omega_1b_512.pt](https://huggingface.co/facebook/VGGT-Omega/tree/main) (access required) |
| `pi3` | Pi3X, image-only | [model.safetensors](https://huggingface.co/yyfz233/Pi3X/blob/main/model.safetensors) |

## Run the pipeline

```bash
python -m data_preparation.run --images dataset/scene01/images \
  --scene-key custom/scene01 --method vggt --model-weights /path/to/vggt/model.pt \
  --output prepared/scene01
```

Use a new output scene directory. The pipeline prepares every image set. FFBA requires at least two views and ten tracks observed in two or more views.

```text
prepared/scene01/
  scene.json                            # Source scene and selected/excluded views
  chunk000/
    images.json                         # Ordered paths to original RGB files
    chunk.json                          # Scene identity, image names, and sizes
    sparse_GT/                          # Optional reference for this image set
      gt_reference.pt
    tracks_aliked_lightglue/
      tracks.pt                         # Shared observations in original pixels
    sparse_vggt/                        # Or sparse_omega / sparse_pi3
      geometry_init.pt                  # FFBA input
      cameras.txt
      images.txt
      points3D.txt                       # COLMAP text export
  chunk001/
    ...
```

For `omega` or `pi3`, change `--method` and supply the matching weights. `--model-repo` optionally selects an existing initializer checkout. `--device cpu` is supported, although RGB reconstruction is much faster on CUDA.

Without a reference, images in a directory are sorted by filename. Use zero-padded filenames or pass `--image-list` with an ordered JSON array of paths relative to that list. With a reference, registered camera order determines the selected image order. `--scene-key` identifies the original source scene and seeds its image-set selection.

Add `--reference /path/to/reference` when existing reference camera poses are available. References are optional for preparation, FFBA inference, and reprojection-based training. They are used for camera evaluation. The pipeline imports an existing reference; it does not run SfM or treat GFM predictions as ground truth.

## Step 1: Import reference cameras

Skip this step when you do not have reference poses. Otherwise, import a COLMAP text or binary model, or a `gt_reference.pt` file:

```bash
python -m data_preparation.step1_prepare_reference \
  --reference /path/to/colmap/model --output prepared/reference_scene01
```

Reference cameras retain their image identities and sequence order. The output contains `gt_reference.pt` and a `reference.json` description. A COLMAP input also preserves the full camera/image/point model as COLMAP text files. A pose-only input contains no 3D reference model, so no COLMAP point cloud is fabricated. The name `sparse_GT` used in later steps denotes the supplied reference; importing an SfM reconstruction does not make it metric ground truth.

## Step 2: Prepare image sets

```bash
python -m data_preparation.step2_prepare_chunks \
  --images dataset/scene01/images --scene-key custom/scene01 \
  --output prepared/scene01
```

Pass `--reference prepared/reference_scene01` to select the registered views in reference order and associate their poses with each chunk. RGB files absent from the reference are excluded and listed in `scene.json`, together with `excluded_unregistered_count`. A reference image missing on disk or matching ambiguously is an error. When the reference includes image dimensions, they must agree with the RGB files.

A scene with 2–96 selected views forms one image set. Longer sequences use seeded, variable-length windows drawn with mean 36 and standard deviation 10. Adjacent windows can overlap by up to 30% of the shorter window. Each reference-backed chunk contains `sparse_GT/gt_reference.pt`; a full COLMAP reference additionally produces the corresponding subset model there.

This step preserves the RGB files at their original locations and dimensions. Step 3 resizes its tracking input internally to a maximum long edge of 1,024 pixels, then saves observations in original-image pixels. Step 4 performs the initializer-specific resizing and coordinate transforms. Use a new output directory for a new split.

## Step 3: Build tracks

```bash
python -m data_preparation.step3_build_tracks --chunk prepared/scene01/chunk000 --device cuda
```

The tracker extracts ALIKED features, matches nearby and retrieval-selected views with LightGlue, and verifies matches with USAC_MAGSAC. `tracks_aliked_lightglue/tracks.pt` stores `M_t` of shape `[views, tracks, 2]`, visibility `O_t` of shape `[views, tracks]`, and the original image names and sizes. Its output is shared by all initializers for this chunk. Run Step 3 once per chunk.

## Step 4: Build initial geometry

```bash
python -m data_preparation.step4_build_geometry --chunk prepared/scene01/chunk000 \
  --method vggt --model-weights /path/to/vggt/model.pt --device cuda
```

This step estimates cameras and point maps, maps the shared tracks into the initializer's pixel frame, and initializes sparse points. Each track has a multi-view DLT candidate and a confidence-weighted point-map candidate. Candidate selection uses positive-depth support and reprojection error. Observations must have positive depth and error at most 10 frontend pixels; each surviving track needs at least two views.

To prepare another initializer, reuse the same chunk and tracks:

```bash
python -m data_preparation.step4_build_geometry --chunk prepared/scene01/chunk000 \
  --method omega --model-weights /path/to/vggt_omega_1b_512.pt --device cuda
```

The outputs are stored separately under `sparse_vggt/`, `sparse_omega/`, or `sparse_pi3/`. Each directory includes `geometry_init.pt` and a COLMAP text model. The initialized observations can differ after the initializer-specific geometric filtering. Existing track and geometry outputs are not overwritten; use individual steps to finish missing outputs in a partially prepared scene.

If cameras, tracks, and optional point maps are already available as tensors, Step 4 also accepts:

```bash
python -m data_preparation.step4_build_geometry \
  --input scene/frontend.pt --output scene/geometry_init.pt
```

See [tensor conventions](../docs/geometry.md) for the input dictionary. This mode does not use `--chunk` or run an RGB initializer.

## Training data

Follow the [training guide](../docs/training.md) to assign source scenes to splits and build a manifest from the prepared geometry.
