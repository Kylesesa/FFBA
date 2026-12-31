"""Ordered source images and the frozen 2–96-view window selection rule."""

import hashlib
import json
import random
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def ordered_images(directory=None, image_list=None):
    """Read a filename-sorted directory or an ordered JSON array relative to its file."""
    if (directory is None) == (image_list is None):
        raise ValueError("Supply exactly one image directory or image list")
    if image_list is None:
        directory = Path(directory)
        paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        image_list = Path(image_list)
        names = json.loads(image_list.read_text(encoding="utf-8"))
        if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
            raise ValueError("An image list must be a JSON array of nonempty path strings")
        paths = [image_list.parent / name for name in names]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Image listed in {image_list} does not exist: {path}")
    if len(paths) < 2 or len({path.name for path in paths}) != len(paths):
        raise ValueError("A scene needs at least two images with unique filenames")
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Each view must refer to a different image file")
    return paths


def _window_size(rng):
    for _ in range(64):
        length = round(rng.gauss(36, 10))
        if 2 <= length <= 96:
            return length
    return 36


def chunk_ranges(count, scene_key):
    """Return half-open windows. A neighboring pair may share up to 30% of its shorter window."""
    if count < 2:
        return []
    if count <= 96:
        return [(0, count)]

    signature = f"42|{scene_key}|{count}".encode("utf-8")
    rng = random.Random(int(hashlib.sha256(signature).hexdigest()[:16], 16))
    start, length = 0, _window_size(rng)
    ranges = []
    while count - start > 96:
        length = min(length, count - start - 2)
        end = start + length
        ranges.append((start, end))
        tail = count - end
        if tail <= 96:
            # Fit the last window to the remaining views, including its allowed overlap.
            overlap = min(96 - tail, int(0.30 * length))
            while overlap / min(length, tail + overlap) > 0.30 + 1e-12:
                overlap -= 1
            start = end - overlap
        else:
            following = _window_size(rng)
            start = end - int(0.30 * min(length, following))
            length = following
    ranges.append((start, count))
    return ranges
