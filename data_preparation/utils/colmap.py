"""COLMAP sparse model I/O, reference cropping, and FFBA geometry export.

The readers follow COLMAP's little-endian cameras/images/points3D format.
Text output uses 17 significant digits to preserve double-precision poses.
"""

from dataclasses import dataclass, replace
from pathlib import Path
import struct

import numpy as np
import torch

from ffba.pose import quat_to_mat


# Model IDs and parameter counts used by the source COLMAP reconstructions.
CAMERA_MODELS = (
    ("SIMPLE_PINHOLE", 3), ("PINHOLE", 4), ("SIMPLE_RADIAL", 4),
    ("RADIAL", 5), ("OPENCV", 8), ("OPENCV_FISHEYE", 8),
    ("FULL_OPENCV", 12), ("FOV", 5), ("SIMPLE_RADIAL_FISHEYE", 4),
    ("RADIAL_FISHEYE", 5), ("THIN_PRISM_FISHEYE", 12),
)
PARAMETER_COUNTS = dict(CAMERA_MODELS)


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass
class Image:
    id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray
    point3D_ids: np.ndarray


@dataclass
class Point3D:
    id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2D_idxs: np.ndarray


def _unpack(handle, format_string):
    size = struct.calcsize("<" + format_string)
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"Truncated COLMAP binary file: {handle.name}")
    return struct.unpack("<" + format_string, data)


def _insert(mapping, item):
    if item.id in mapping:
        raise ValueError(f"Duplicate COLMAP record ID: {item.id}")
    mapping[item.id] = item


def _read_binary(directory):
    cameras, images, points = {}, {}, {}
    with (directory / "cameras.bin").open("rb") as handle:
        for _ in range(_unpack(handle, "Q")[0]):
            camera_id, model_id, width, height = _unpack(handle, "iiQQ")
            if not 0 <= model_id < len(CAMERA_MODELS):
                raise ValueError(f"Unsupported COLMAP camera model ID: {model_id}")
            model, count = CAMERA_MODELS[model_id]
            _insert(cameras, Camera(camera_id, model, width, height, np.array(_unpack(handle, "d" * count))))
    with (directory / "images.bin").open("rb") as handle:
        for _ in range(_unpack(handle, "Q")[0]):
            row = _unpack(handle, "idddddddi")
            name = bytearray()
            while True:
                character = handle.read(1)
                if not character:
                    raise ValueError(f"Unterminated image name: {handle.name}")
                if character == b"\0":
                    break
                name.extend(character)
            count = _unpack(handle, "Q")[0]
            rows = [_unpack(handle, "ddq") for _ in range(count)]
            xy = np.array([r[:2] for r in rows], dtype=np.float64).reshape(-1, 2)
            ids = np.array([r[2] for r in rows], dtype=np.int64)
            _insert(images, Image(row[0], np.array(row[1:5]), np.array(row[5:8]), row[8],
                                  name.decode("utf-8"), xy, ids))
    with (directory / "points3D.bin").open("rb") as handle:
        for _ in range(_unpack(handle, "Q")[0]):
            row = _unpack(handle, "QdddBBBd")
            track = np.array([_unpack(handle, "ii") for _ in range(_unpack(handle, "Q")[0])],
                             dtype=np.int64).reshape(-1, 2)
            _insert(points, Point3D(row[0], np.array(row[1:4]), np.array(row[4:7]), row[7],
                                    track[:, 0], track[:, 1]))
    return cameras, images, points


def _data_lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip() and not line.lstrip().startswith("#"):
                yield line.strip()


def _read_text(directory):
    cameras, images, points = {}, {}, {}
    for line in _data_lines(directory / "cameras.txt"):
        row = line.split()
        _insert(cameras, Camera(int(row[0]), row[1], int(row[2]), int(row[3]),
                                np.array(row[4:], dtype=np.float64)))
    with (directory / "images.txt").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = line.strip().split(maxsplit=9)
            if len(row) != 10:
                raise ValueError("Each COLMAP image must have a pose and filename")
            observations = handle.readline()
            if observations == "":
                raise ValueError("Missing COLMAP image observation line")
            values = observations.split()
            if len(values) % 3:
                raise ValueError("COLMAP observations must contain x/y/point_id triples")
            xy = np.array([(float(values[i]), float(values[i+1])) for i in range(0, len(values), 3)],
                          dtype=np.float64).reshape(-1, 2)
            ids = np.array([int(values[i]) for i in range(2, len(values), 3)], dtype=np.int64)
            _insert(images, Image(int(row[0]), np.array(row[1:5], dtype=np.float64),
                                  np.array(row[5:8], dtype=np.float64), int(row[8]), row[9], xy, ids))
    for line in _data_lines(directory / "points3D.txt"):
        row = line.split()
        if len(row) < 8 or len(row[8:]) % 2:
            raise ValueError("Invalid COLMAP point record")
        track = np.array(row[8:], dtype=np.int64).reshape(-1, 2)
        _insert(points, Point3D(int(row[0]), np.array(row[1:4], dtype=np.float64),
                                np.array(row[4:7], dtype=np.int64), float(row[7]), track[:, 0], track[:, 1]))
    return cameras, images, points


def resolve_model(path):
    """Find a complete text or binary model at path, path/sparse, or their /0."""
    path = Path(path).expanduser().resolve()
    for candidate in (path, path / "0", path / "sparse", path / "sparse" / "0"):
        for extension in ("bin", "txt"):
            if all((candidate / f"{name}.{extension}").is_file()
                   for name in ("cameras", "images", "points3D")):
                return candidate, extension
    raise FileNotFoundError(f"No complete COLMAP model found under {path}")


def camera_intrinsics(camera):
    """Return the pinhole part of K; distortion parameters remain in Camera."""
    if camera.model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL",
                        "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}:
        focal, cx, cy = camera.params[:3]
        fx = fy = focal
    else:
        fx, fy, cx, cy = camera.params[:4]
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])


def validate_model(model):
    """Check pose validity and both directions of every image/point observation."""
    cameras, images, points = model
    if len(images) < 2:
        raise ValueError("A reference must contain at least two registered images")
    names = [image.name for image in images.values()]
    if len(set(names)) != len(names) or any(not n or "\n" in n or "\r" in n for n in names):
        raise ValueError("COLMAP image names must be unique nonempty single-line strings")
    for camera in cameras.values():
        if camera.model not in PARAMETER_COUNTS or camera.params.shape != (PARAMETER_COUNTS[camera.model],):
            raise ValueError(f"Unsupported or malformed camera: {camera.id}")
        if min(camera.width, camera.height) <= 0 or not np.isfinite(camera.params).all():
            raise ValueError(f"Invalid camera dimensions or parameters: {camera.id}")
        if (camera_intrinsics(camera)[[0, 1], [0, 1]] <= 0).any():
            raise ValueError(f"Nonpositive focal length: {camera.id}")
    reverse_tracks = {point_id: set() for point_id in points}
    for image in images.values():
        if (image.camera_id not in cameras or image.qvec.shape != (4,) or image.tvec.shape != (3,)
                or not np.isfinite(image.qvec).all() or not np.isfinite(image.tvec).all()
                or not np.isfinite(np.linalg.norm(image.qvec)) or np.linalg.norm(image.qvec) == 0):
            raise ValueError(f"Invalid pose or camera reference: {image.id}")
        if image.xys.shape != (len(image.point3D_ids), 2) or not np.isfinite(image.xys).all():
            raise ValueError(f"Invalid image observations: {image.id}")
        for index, point_id in enumerate(image.point3D_ids):
            if point_id == -1:
                continue
            if point_id not in points:
                raise ValueError(f"Image {image.id} references missing point {point_id}")
            reverse_tracks[point_id].add((image.id, index))
    for point in points.values():
        # COLMAP uses -1 when a new point has no reprojection error yet.
        if (point.xyz.shape != (3,) or not np.isfinite(point.xyz).all()
                or not np.isfinite(point.error) or (point.error < 0 and point.error != -1)
                or point.rgb.shape != (3,) or ((point.rgb < 0) | (point.rgb > 255)).any()
                or point.image_ids.shape != point.point2D_idxs.shape):
            raise ValueError(f"Invalid point: {point.id}")
        track = list(zip(point.image_ids.tolist(), point.point2D_idxs.tolist()))
        if (len(set(track)) != len(track) or len(set(point.image_ids.tolist())) != len(track)
                or set(track) != reverse_tracks[point.id]):
            raise ValueError(f"Inconsistent bidirectional observations for point {point.id}")


def read_model(path):
    directory, extension = resolve_model(path)
    model = _read_binary(directory) if extension == "bin" else _read_text(directory)
    validate_model(model)
    return model


def _matched_points(image, columns):
    matched = image.point3D_ids != -1
    indices = np.array([columns[pid] for pid in image.point3D_ids[matched]], dtype=np.int64)
    return indices, image.xys[matched]


def load_geometry(path):
    """Load FFBA tensors or an existing COLMAP reconstruction, without retriangulation."""
    path = Path(path)
    if path.is_file() and path.suffix in {".bin", ".txt"}:
        raise ValueError("Pass the directory containing cameras, images and points3D, not a single file.")
    if not path.is_dir():
        return torch.load(path, map_location="cpu", weights_only=True), None

    model = read_model(path)
    cameras, images, points = model
    views = [images[i] for i in sorted(images)]
    lenses = [cameras[view.camera_id] for view in views]
    if any(c.model not in {"PINHOLE", "SIMPLE_PINHOLE"} for c in lenses):
        raise ValueError("FFBA requires PINHOLE or SIMPLE_PINHOLE. Undistort the model with COLMAP first.")
    if not points:
        raise ValueError("The COLMAP model has no 3D points. A pose-only model cannot initialize FFBA.")

    # COLMAP IDs are not array offsets. Keep a deterministic order for inference and export.
    columns = {pid: i for i, pid in enumerate(sorted(points))}
    pixels = torch.zeros(len(views), len(points), 2, dtype=torch.float32)
    visible = torch.zeros(len(views), len(points), dtype=torch.bool)
    for row, image in enumerate(views):
        indices, xy = _matched_points(image, columns)
        pixels[row, indices] = torch.from_numpy(xy).float()
        visible[row, indices] = True
    geometry = {
        "image_names": [view.name for view in views],
        "meta": {"export_image_sizes_hw": [(c.height, c.width) for c in lenses]},
        "qvecs": torch.from_numpy(np.stack([view.qvec for view in views])).float(),
        "tvecs": torch.from_numpy(np.stack([view.tvec for view in views])).float(),
        "intrinsics": torch.from_numpy(np.stack([camera_intrinsics(c) for c in lenses])).float(),
        "points3d": torch.from_numpy(np.stack([points[pid].xyz for pid in columns])).float(),
        "M_t": pixels, "O_t": visible,
    }
    return geometry, model


def export_refined_model(source, refined, output):
    """Update a COLMAP model in ID order, keeping colors, keypoints and track links."""
    cameras, images, points = source
    columns = {pid: i for i, pid in enumerate(sorted(points))}
    xyz = refined["points3d"].numpy()
    if len(xyz) != len(points) or refined["image_names"] != [images[i].name for i in sorted(images)]:
        raise ValueError("Refined geometry does not match the source model")
    qvecs = refined["qvecs"].double()
    rotations = quat_to_mat(qvecs[:, [1, 2, 3, 0]]).numpy()
    errors = np.zeros(len(points))
    new_cameras, new_images = {}, {}
    for row, image_id in enumerate(sorted(images)):
        image = images[image_id]
        k = refined["intrinsics"][row].numpy()
        q = qvecs[row].numpy()
        t = refined["tvecs"][row].numpy()
        # Focal updates are per view, even when the input shares a camera.
        new_cameras[image_id] = replace(cameras[image.camera_id], id=image_id, model="PINHOLE",
                                        params=k[[0, 1, 0, 1], [0, 1, 2, 2]])
        new_images[image_id] = replace(image, camera_id=image_id, qvec=q / np.linalg.norm(q), tvec=t)

        # COLMAP stores the mean track error in the original image pixels.
        indices, xy = _matched_points(image, columns)
        projected = (xyz[indices] @ rotations[row].T + t) @ k.T
        if (np.abs(projected[:, 2]) <= 1e-12).any():
            raise ValueError(f"Undefined reprojection in image {image_id}")
        errors[indices] += np.linalg.norm(projected[:, :2] / projected[:, 2:] - xy, axis=1)
    new_points = {}
    for pid, i in columns.items():
        count = len(points[pid].image_ids)
        error = errors[i] / count if count else -1.0
        new_points[pid] = replace(points[pid], xyz=xyz[i], error=error)
    write_model((new_cameras, new_images, new_points), output)


def write_model(model, output):
    """Write a complete COLMAP text model, preserving camera models and precision."""
    validate_model(model)
    cameras, images, points = model
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    def floats(values):
        return " ".join(format(float(value), ".17g") for value in values)
    with (output / "cameras.txt").open("w", encoding="utf-8") as handle:
        handle.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS\n")
        for camera in sorted(cameras.values(), key=lambda item: item.id):
            handle.write(f"{camera.id} {camera.model} {camera.width} {camera.height} {floats(camera.params)}\n")
    with (output / "images.txt").open("w", encoding="utf-8") as handle:
        handle.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME; next line: X Y POINT3D_ID\n")
        for image in sorted(images.values(), key=lambda item: item.id):
            handle.write(f"{image.id} {floats(image.qvec)} {floats(image.tvec)} {image.camera_id} {image.name}\n")
            handle.write(" ".join(f"{floats(xy)} {int(point_id)}" for xy, point_id in
                                  zip(image.xys, image.point3D_ids)) + "\n")
    with (output / "points3D.txt").open("w", encoding="utf-8") as handle:
        handle.write("# POINT3D_ID X Y Z R G B ERROR TRACK(image_id point2D_idx)\n")
        for point in sorted(points.values(), key=lambda item: item.id):
            rgb = " ".join(str(int(value)) for value in point.rgb)
            track = " ".join(f"{int(image)} {int(index)}" for image, index in
                             zip(point.image_ids, point.point2D_idxs))
            handle.write(f"{point.id} {floats(point.xyz)} {rgb} {point.error:.17g} {track}\n")


def subset_model(model, source_names, output_names):
    """Crop a reference to selected views, retaining points observed at least twice."""
    cameras, images, points = model
    by_name = {image.name: image for image in images.values()}
    selected = [by_name[name] for name in source_names]
    remap = {image.id: index+1 for index, image in enumerate(selected)}
    new_cameras, new_images, new_points = {}, {}, {}
    observations = {new_id: [] for new_id in remap.values()}
    for point in points.values():
        kept = [(remap[int(image)], int(index), images[int(image)].xys[int(index)])
                for image, index in zip(point.image_ids, point.point2D_idxs) if int(image) in remap]
        if len(kept) < 2:
            continue
        point_id = len(new_points)+1
        track_images, track_indices = [], []
        for image_id, _, xy in kept:
            track_images.append(image_id)
            track_indices.append(len(observations[image_id]))
            observations[image_id].append((xy, point_id))
        new_points[point_id] = replace(point, id=point_id, image_ids=np.array(track_images),
                                        point2D_idxs=np.array(track_indices))
    for index, (image, name) in enumerate(zip(selected, output_names), 1):
        new_cameras[index] = replace(cameras[image.camera_id], id=index)
        rows = observations[index]
        new_images[index] = replace(image, id=index, camera_id=index, name=name,
                                    xys=np.array([xy for xy, _ in rows]).reshape(-1, 2),
                                    point3D_ids=np.array([point for _, point in rows], dtype=np.int64))
    return new_cameras, new_images, new_points


def export_geometry(geometry, output):
    """Export an FFBA geometry dictionary to a COLMAP text model at output."""
    from ffba.io import geometry_inputs

    graph = geometry_inputs(geometry)
    def array(value):
        return torch.as_tensor(value).detach().cpu().numpy()
    qvecs, tvecs = array(geometry["qvecs"]), array(geometry["tvecs"])
    intrinsics, points = array(graph["intrinsics"]), array(graph["S_init"])
    pixels, visible = array(graph["M_t"]), array(graph["O_t"]).astype(bool)
    cameras, images, sparse_points = {}, {}, {}
    tracks = [[] for _ in points]
    for view, (name, size) in enumerate(zip(graph["image_names"], array(graph["image_sizes_hw"]))):
        image_id = view+1
        k = intrinsics[view]
        cameras[image_id] = Camera(image_id, "PINHOLE", int(size[1]), int(size[0]),
                                   np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]]))
        point_ids = np.flatnonzero(visible[view])
        images[image_id] = Image(image_id, qvecs[view], tvecs[view], image_id, name,
                                pixels[view, point_ids], point_ids+1)
        for index, point in enumerate(point_ids):
            tracks[point].append((image_id, index))
    for index, (point, track) in enumerate(zip(points, tracks), 1):
        pair = np.array(track, dtype=np.int64).reshape(-1, 2)
        sparse_points[index] = Point3D(index, point, np.array([128, 128, 128]), 0., pair[:, 0], pair[:, 1])
    write_model((cameras, images, sparse_points), output)
    return Path(output)
