# Training FFBA

## Prepare a dataset

Assign entire source scenes to training, validation, or test before [preparing geometry](../data_preparation/README.md). All image sets and initializers from the same scene must stay in one split. Training loads the saved geometry, so it never reruns tracking or RGB initialization.

For example, save the following assignments in `scene_split.json`, using your `--scene-key` values:

```json
{"custom/scene01": "train", "custom/scene02": "val"}
```

Prepare both scenes with the same initializers. Each graph needs 2–96 views and at least ten tracks seen in two or more views. Then build the manifest:

```bash
python -m data_preparation.build_manifest \
  --scenes prepared/scene01 prepared/scene02 --splits scene_split.json \
  --methods vggt --output items.jsonl
```

List additional prepared initializers with `--methods vggt omega pi3`. The JSONL contains one row per sample, with geometry paths relative to the manifest. A manually written manifest uses the same fields:

```jsonl
{"id":"s01-c000-vggt","scene":"custom/scene01","split":"train","method":"vggt","geometry":"prepared/scene01/chunk000/sparse_vggt/geometry_init.pt"}
{"id":"s02-c000-vggt","scene":"custom/scene02","split":"val","method":"vggt","geometry":"prepared/scene02/chunk000/sparse_vggt/geometry_init.pt"}
```

## Train and resume

Place this `dataset.json` next to `items.jsonl`. The quota is the number of training graphs per rank per epoch.

```json
{"stores":[{"name":"my_dataset","manifest":"items.jsonl","quota":2,"validation_samples":1}]}
```

```bash
python train.py --data dataset.json --output runs/custom --epochs 10
python train.py --data dataset.json --output runs/custom --epochs 20 --resume
```

`--epochs` sets the stopping epoch of the full learning-rate schedule; it does not compress that schedule into the requested number of epochs.

## Three-dataset configuration

[configs/paper.json](../configs/paper.json) provides the training proportions. Create the three JSONL manifests named there, or edit their paths; paths are relative to the configuration. Include all three initializers in each dataset.

Use the corresponding [scene split](../configs/splits/) as `--splits` for each manifest. The example samples validation graphs from your files. Reproducing the exact validation set also requires the original sample IDs and geometry.

```bash
torchrun --standalone --nproc-per-node=8 train.py \
  --data configs/paper.json --output runs/full --epochs 1000 --accumulation 2 --seed 42
```

| Dataset | Training graphs per rank and epoch | Validation graphs per dataset |
| --- | ---: | ---: |
| MVImgNet | 500 | 512 |
| DL3DV-10K | 334 | 512 |
| ScanNet++ | 166 | 512 |

The sampler balances initializers within each store. The default eight-rank recipe makes 500 AdamW updates per epoch. The learning rate warms from `1e-6` to `2e-4` over five epochs, holds through epoch 50, then decays in cosine segments through epochs 600, 800 and 1,000.

## Loss and checkpoints

Each layer uses all original observations with camera-space depth `z > 0.1`, including edges filtered from message passing. Pixel residuals are scaled by `2 / (0.01 × image long edge)` before confidence weighting. Keep a consistent scene scale: a graph with no valid observation in any layer cannot supervise training.

The trainer writes `best.pt` for the lowest quota-weighted raw validation loss, `best_ema.pt` for the best EMA evaluation performed every five epochs, and `latest.pt` for recovery from the last complete epoch. Resume with the same dataset configuration, world size, seed and accumulation.
