"""Read pinhole cameras and fixed 2D tracks in the FFBA geometry format."""

from contextlib import contextmanager
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import torch


@contextmanager
def atomic_output(path):
    """Publish a complete file via a temporary file on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        staging = Path(handle.name)
    try:
        yield staging
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def _image_names(values):
    if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) and v for v in values):
        raise ValueError("image_names must be a list of nonempty strings")
    names = list(values)
    if len(set(names)) != len(names):
        raise ValueError("Image names must be unique within each reconstruction")
    return names


def _integer_tensor(values, name):
    """Reject fractional indices and dimensions instead of silently truncating them."""
    raw = torch.as_tensor(values)
    if raw.is_complex() or raw.dtype == torch.bool or not torch.isfinite(raw).all():
        raise ValueError(f"{name} must contain finite integers")
    integers = raw.long()
    if not torch.equal(raw, integers.to(raw.dtype)):
        raise ValueError(f"{name} must contain integers")
    return integers


def validate_intrinsics(intrinsics):
    """Validate the zero-skew pinhole model used by FFBA and its ray metrics."""
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise ValueError("intrinsics must have shape [views,3,3]")
    if not torch.isfinite(intrinsics).all() or (intrinsics[:, [0, 1], [0, 1]] <= 0).any():
        raise ValueError("Pinhole intrinsics must be finite with positive fx and fy")
    off_diagonal = intrinsics[:, [0, 1, 2, 2], [1, 0, 0, 1]]
    if (off_diagonal != 0).any() or (intrinsics[:, 2, 2] != 1).any():
        raise ValueError("Expected zero-skew pinhole intrinsics [[fx,0,cx],[0,fy,cy],[0,0,1]]")


def image_alignment(image_names, reference_names):
    """Return reference indices in input order. Permit a larger GT sequence."""
    names = _image_names(image_names)
    refs = _image_names(reference_names)
    exact = {name: i for i, name in enumerate(refs)}
    by_filename = {}
    for i, name in enumerate(refs):
        by_filename.setdefault(PurePosixPath(name).name, []).append(i)
    indices = []
    for name in names:
        if name in exact:
            indices.append(exact[name])
        else:
            matches = by_filename.get(PurePosixPath(name).name, [])
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous reference image: {name}")
            indices.append(matches[0])
    if len(set(indices)) != len(indices):
        raise ValueError("Multiple input views map to the same reference image")
    return torch.tensor(indices, dtype=torch.long)


def encode_cameras(qvecs, tvecs, intrinsics, sizes):
    """Convert COLMAP wxyz to t, xyzw, vertical FoV, horizontal FoV."""
    qvecs = torch.as_tensor(qvecs).float()
    tvecs = torch.as_tensor(tvecs).float()
    intrinsics = torch.as_tensor(intrinsics).float()
    views = len(sizes)
    if qvecs.shape != (views, 4) or tvecs.shape != (views, 3) or intrinsics.shape != (views, 3, 3):
        raise ValueError("Camera tensors must have shapes [V,4], [V,3], [V,3,3]")
    validate_intrinsics(intrinsics)
    norms = qvecs.norm(dim=-1)
    if not torch.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Each camera needs a finite, nonzero quaternion")
    focals = torch.stack((intrinsics[:, 1, 1], intrinsics[:, 0, 0]), dim=-1)
    # The training loader evaluates atan in double before storing the FoV in float32.
    fov = (2 * torch.atan(sizes.double() / (2 * focals.double().clamp_min(1e-6)))).float()
    return torch.cat((tvecs, qvecs[:, [1, 2, 3, 0]], fov), dim=-1)


def observation_tensors(geometry):
    """Recover dense view × track tensors from a loose graph or track-major CSR."""
    if "observations_csr" not in geometry:
        return torch.as_tensor(geometry["M_t"]).float(), torch.as_tensor(geometry["O_t"])
    csr = geometry["observations_csr"]
    if csr["format"] != "track_csr_v1":
        raise ValueError(f"Unknown observation format: {csr['format']}")
    shape = _integer_tensor(csr["shape"], "CSR shape")
    if shape.shape != (2,) or (shape < 0).any():
        raise ValueError("CSR shape must contain nonnegative view and track counts")
    views, tracks = shape.tolist()
    ptr = _integer_tensor(csr["track_ptr"], "CSR track pointers")
    view = _integer_tensor(csr["view_idx"], "CSR view indices")
    xy = torch.as_tensor(csr["xy"]).float()
    if view.ndim != 1:
        raise ValueError("CSR view indices must be one-dimensional")
    if ptr.shape != (tracks + 1,) or ptr[0] != 0 or ptr[-1] != len(view) or (ptr[1:] < ptr[:-1]).any():
        raise ValueError("Invalid CSR track pointers")
    if xy.shape != (len(view), 2) or (view < 0).any() or (view >= views).any():
        raise ValueError("Invalid CSR observations")
    point = torch.arange(tracks).repeat_interleave(ptr[1:] - ptr[:-1])
    visibility = torch.zeros((views, tracks), dtype=torch.bool)
    visibility[view, point] = True
    if visibility.sum() != len(view):
        raise ValueError("Duplicate (view, track) edge")
    pixels = torch.zeros((views, tracks, 2), dtype=xy.dtype)
    pixels[view, point] = xy
    return pixels, visibility


def geometry_inputs(geometry):
    """Return one graph in CPU memory, preserving the input's view and track order."""
    if not isinstance(geometry, Mapping):
        raise ValueError("Geometry must be a dictionary of cameras, points and observations")
    names = _image_names(geometry["image_names"])
    intrinsics = torch.as_tensor(geometry["intrinsics"]).float()
    points = torch.as_tensor(geometry["points3d"]).float()
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points3d must have shape [tracks,3]")
    pixels, visibility = observation_tensors(geometry)
    views, tracks = len(names), len(points)
    if views < 2 or tracks < 1:
        raise ValueError("Geometry needs at least two unique views and one track")
    if pixels.shape != (views, tracks, 2) or visibility.shape != (views, tracks):
        raise ValueError("points3d, M_t and O_t must share view/track dimensions")
    observed = visibility > 0.5
    if not ((visibility == 0) | (visibility == 1)).all() or not observed.any():
        raise ValueError("O_t must be binary and contain at least one observation")
    meta = geometry.get("meta") or {}
    if not isinstance(meta, Mapping):
        raise ValueError("Geometry metadata must be a dictionary")
    sizes = meta.get("export_image_sizes_hw")
    if sizes is None:
        shared_size = meta.get("export_image_size_hw", geometry.get("image_size"))
        if shared_size is None:
            raise ValueError("Geometry requires image_size or meta.export_image_sizes_hw")
        sizes = torch.as_tensor(shared_size).expand(views, 2)
    sizes = _integer_tensor(sizes, "Image sizes")
    if sizes.shape != (views, 2) or (sizes <= 0).any():
        raise ValueError("Expected a positive [height,width] for every view")
    pose = encode_cameras(geometry["qvecs"], geometry["tvecs"], intrinsics, sizes)
    for name, value in (("V_init", pose), ("points3d", points), ("intrinsics", intrinsics),
                        ("observed image coordinates", pixels[observed])):
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite {name}")
    # The network expects one representative canvas. Projection metrics use each view's size.
    return dict(M_t=pixels, O_t=observed.float(), S_init=points, V_init=pose,
                intrinsics=intrinsics, image_sizes_hw=sizes, image_names=names,
                image_size_hw=sizes.sort(dim=0).values[views // 2])
