"""Image loading for tracks and reversible geometry-model pixel transforms."""

from __future__ import annotations

import math

import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms.functional import to_tensor


def _model_image(source, method):
    width, height = source.size
    if source.mode == "RGBA" and method != "pi3":
        white = Image.new("RGBA", source.size, (255, 255, 255, 255))
        source = Image.alpha_composite(white, source)
    image = source.convert("RGB")
    offset_x = offset_y = 0.0
    if method == "pi3":
        # Fit as many 14x14 patches as the 255k-pixel budget permits.
        scale = math.sqrt(255000 / (width * height))
        cols = max(1, round(width * scale / 14))
        rows = max(1, round(height * scale / 14))
        while cols * rows * 14**2 > 255000:
            if rows == 1 or (cols > 1 and cols / rows > width / height):
                cols -= 1
            else:
                rows -= 1
        new_w, new_h = cols * 14, rows * 14
        scale_x, scale_y = new_w / width, new_h / height
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    elif method == "vggt":
        new_w = 518
        new_h = round(height * (new_w / width) / 14) * 14
        if new_h == 0:
            raise ValueError(f"Image {source.size} is too wide for the VGGT crop profile.")
        scale_x, scale_y = new_w / width, new_h / height
        image = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
        if new_h > 518:
            top = (new_h - 518) // 2
            image = image.crop((0, top, 518, top + 518))
            offset_y = -float(top)
    elif method == "omega":
        from vggt_omega.utils import load_fn

        cropped = load_fn._crop_to_supported_aspect_ratio(image)
        crop_w, crop_h = cropped.size
        new_h, new_w = load_fn._balanced_target_shape(crop_h / crop_w, 512, 16)
        scale_x, scale_y = new_w / crop_w, new_h / crop_h
        offset_x = -((width - crop_w) // 2) * scale_x
        offset_y = -((height - crop_h) // 2) * scale_y
        image = cropped.resize((new_w, new_h), Image.Resampling.BICUBIC)
    else:
        raise ValueError(f"Unknown initializer {method!r}.")
    transform = dict(scale_x_to_ff=scale_x, scale_y_to_ff=scale_y,
                     pad_left_to_ff=offset_x, pad_top_to_ff=offset_y)
    return to_tensor(image), transform


def _source_images(paths):
    """Keep the source color mode so model-specific alpha handling is preserved."""
    paths = list(paths)
    if not paths:
        raise ValueError("No input images were supplied")
    for path in paths:
        with Image.open(path) as source:
            width, height = source.size
            if min(width, height) < 16:
                raise ValueError(f"Image {path} must be at least 16 pixels on each axis; got {source.size}")
            yield source, (height, width)


def load_tracking_images(paths):
    """Step 3 uses RGB at long edge 1024 and exports tracks in source pixels."""
    images, sizes = [], []
    for source, (height, width) in _source_images(paths):
        rgb = source.convert("RGB")
        scale = min(1.0, 1024 / max(height, width))
        if scale < 1.0:
            shape = (max(1, round(width * scale)), max(1, round(height * scale)))
            rgb = rgb.resize(shape, Image.Resampling.BILINEAR)
        images.append(to_tensor(rgb)[None])
        sizes.append((height, width))
    return images, sizes


def load_model_images(paths, method):
    """Step 4 loads its own canvas and the reversible source-to-canvas affine."""
    model_images, original_sizes, transforms = [], [], []
    for source, size in _source_images(paths):
        model_image, transform = _model_image(source, method)
        model_images.append(model_image)
        original_sizes.append(size)
        transforms.append(transform)

    canvas_h = max(image.shape[-2] for image in model_images)
    canvas_w = max(image.shape[-1] for image in model_images)
    for index, (image, transform) in enumerate(zip(model_images, transforms)):
        h, w = image.shape[-2:]
        dx, dy = canvas_w - w, canvas_h - h
        left, top = dx // 2, dy // 2
        model_images[index] = F.pad(image, (left, dx-left, top, dy-top), value=1.0)
        # Per-view padding matters for mixed portrait/landscape batches.
        transform["pad_left_to_ff"] += left
        transform["pad_top_to_ff"] += top
        transform["content_box"] = (left, top, left + w, top + h)
    return torch.stack(model_images), original_sizes, transforms
