"""Load prepared graphs and draw method-balanced samples across datasets."""

import gzip
import hashlib
import io
import json
import logging
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import ConcatDataset, Dataset, Sampler

from .io import geometry_inputs


class Record(NamedTuple):
    method: str
    path: Path
    offset: int | None
    length: int | None


class Graphs(Dataset):
    def __init__(self, records, *, training=False):
        self.records = records
        self.training = training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        requested = self.records[index]
        graph = self._load(requested)
        if graph is not None:
            return graph
        if not self.training:
            raise ValueError(f"Validation graph has fewer than 10 supported tracks: {requested}")

        # The published sampler advanced to the next record of the same training
        # split when a graph had too few tracks. The log identifies both graphs.
        attempts = min(10, len(self.records))
        for offset in range(1, attempts):
            candidate = self.records[(index + offset) % len(self.records)]
            graph = self._load(candidate)
            if graph is not None:
                logging.warning("Too few tracks in %s; training on %s", requested, candidate)
                return graph
        raise ValueError(f"No supported training graph found for {requested} in {attempts} attempts")

    @staticmethod
    def _load(record):
        _, path, offset, length = record
        with path.open("rb") as handle:
            if offset is None:
                source = handle
            else:
                handle.seek(offset)
                payload = handle.read(length)
                if len(payload) != length:
                    raise IOError(f"Truncated geometry in {path} at offset {offset}")
                source = io.BytesIO(payload)
            geometry = torch.load(source, weights_only=True, map_location="cpu")
        # A prepared graph can legitimately have no surviving tracks.
        if torch.as_tensor(geometry["points3d"]).shape == (0, 3):
            return None
        graph = geometry_inputs(geometry)
        mask = graph["O_t"] > 0.5
        keep = mask.sum(0) >= 2
        if not 2 <= mask.shape[0] <= 96:
            raise ValueError(f"Expected 2–96 views in {record}, received {mask.shape[0]}")
        if keep.sum().item() < 10:
            return None
        graph["M_t"] = graph["M_t"][:, keep]
        graph["O_t"] = graph["O_t"][:, keep]
        graph["S_init"] = graph["S_init"][keep]
        return graph


def _stable_seed(*parts):
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _packed_rows(root, methods):
    """The training store indexes individual geometry payloads inside tar shards."""
    database = (root / "manifest.sqlite").resolve().as_uri() + "?mode=ro"
    query = """SELECT sample_id, source_dataset_name, scene_id, split, method,
                      shard_path, geometry_offset, geometry_length
               FROM samples WHERE method IN ({}) ORDER BY sample_id"""
    paths = {}
    with closing(sqlite3.connect(database, uri=True)) as db:
        for item, dataset, scene, split, method, shard, offset, length in db.execute(
            query.format(",".join("?" for _ in methods)), methods
        ):
            if shard not in paths:
                paths[shard] = root / shard
            yield item, f"{dataset}/{scene}", split, Record(method, paths[shard], offset, length)


def _loose_rows(path):
    with path.open(encoding="utf-8") as manifest:
        for number, line in enumerate(manifest, start=1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON") from exc
                if not isinstance(row, dict) or any(
                    not isinstance(row.get(key), str) or not row[key].strip()
                    for key in ("geometry", "scene", "split", "method")
                ):
                    raise ValueError(
                        f"{path}:{number}: geometry, scene, split and method must be nonempty strings"
                    )
                if "id" in row and (not isinstance(row["id"], str) or not row["id"].strip()):
                    raise ValueError(f"{path}:{number}: id must be a nonempty string")
                geometry = path.parent / row["geometry"]
                yield row.get("id", str(geometry)), row["scene"], row["split"], Record(
                    row["method"], geometry, None, None
                )


def _balanced_validation(records, count):
    pools = defaultdict(list)
    for index, record in enumerate(records):
        pools[record.method].append(index)
    selected = []
    base, extra = divmod(count, len(pools))
    for i, method in enumerate(sorted(pools)):
        quota = base + int(i < extra)
        pool = pools[method]
        if quota > len(pool):
            raise ValueError(f"Validation pool {method!r} has {len(pool)} records, requires {quota}")
        rng = torch.Generator().manual_seed(_stable_seed(2024, "val", method))
        positions = torch.randperm(len(pool), generator=rng)[:quota].tolist()
        selected.extend(pool[pos] for pos in positions)
    return [records[i] for i in sorted(selected)]


def load_stores(config_path):
    """Read scene-disjoint splits and freeze the validation membership before training."""
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    if not isinstance(config, dict) or not isinstance(config.get("stores"), list) or not config["stores"]:
        raise ValueError("The dataset configuration needs a nonempty 'stores' list")
    parent = config_path.resolve().parent
    fingerprint = hashlib.sha256(config_path.read_bytes())
    training, validation, names, quotas = [], [], [], []
    all_scenes, all_geometries, resolved_paths = {}, {}, {}
    for spec in config["stores"]:
        if not isinstance(spec, dict):
            raise ValueError("Each store must be a JSON object")
        name = spec.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"Invalid or duplicate store name {name!r}")
        quota, count = spec.get("quota"), spec.get("validation_samples")
        if any(type(value) is not int or value < 1 for value in (quota, count)):
            raise ValueError(f"{name}: training quota and validation count must be positive integers")
        if ("manifest" in spec) == ("root" in spec):
            raise ValueError(f"{name}: supply one of 'manifest' and 'root'")
        if "manifest" in spec:
            manifest = parent / spec["manifest"]
            rows = _loose_rows(manifest)
        else:
            root = parent / spec["root"]
            manifest = root / "manifest.sqlite"
            methods = spec.get("methods")
            if (not isinstance(methods, list) or not methods
                    or any(not isinstance(m, str) or not m.strip() for m in methods)
                    or len(set(methods)) != len(methods)):
                raise ValueError(f"{name}: methods must list unique nonempty initializer names")
            rows = _packed_rows(root, methods)
        manifest_sha = _sha256(manifest)
        if spec.get("manifest_sha256", manifest_sha) != manifest_sha:
            raise ValueError(f"{name}: manifest checksum mismatch")
        fingerprint.update(manifest_sha.encode())

        assignments, fixed = None, None
        if "split_file" in spec:
            split_path = parent / spec["split_file"]
            split_sha = _sha256(split_path)
            if spec.get("split_sha256", split_sha) != split_sha:
                raise ValueError(f"{name}: scene split checksum mismatch")
            fingerprint.update(split_sha.encode())
            with gzip.open(split_path, "rt", encoding="utf-8") as handle:
                split_data = json.load(handle)
            assignments = split_data["scene_assignments"]
            fixed = set(split_data["validation_ids"])
            if len(fixed) != count:
                raise ValueError(f"{name}: validation cohort size differs from the configuration")

        train, val = [], []
        scenes, validation_ids = {}, set()
        # Packed sample IDs are primary keys. File manifests need an explicit duplicate check.
        loose_ids = set()
        for item, scene, split, record in rows:
            if "manifest" in spec:
                if item in loose_ids:
                    raise ValueError(f"{name}: duplicate item {item}")
                loose_ids.add(item)
            if assignments is not None:
                split = assignments[scene]
            if scenes.setdefault(scene, split) != split:
                raise ValueError(f"{name}: scene {scene} occurs in multiple splits")
            if all_scenes.setdefault(scene, split) != split:
                raise ValueError(
                    f"Scene {scene!r} occurs in different splits across stores; "
                    "use a dataset-qualified scene ID for each source scene"
                )
            if record.path not in resolved_paths:
                resolved_paths[record.path] = record.path.resolve()
            identity = (resolved_paths[record.path], record.offset, record.length)
            if identity in all_geometries:
                raise ValueError(
                    f"{name}: duplicate geometry {record.path}; already listed in {all_geometries[identity]}"
                )
            all_geometries[identity] = f"{name}/{item}"
            if split == "train":
                train.append(record)
            elif split == "val":
                if fixed is None or item in fixed:
                    val.append(record)
                    validation_ids.add(item)
            elif split != "test":
                raise ValueError(f"{name}: unknown split {split!r}")
        if not train or not val:
            raise ValueError(f"{name}: both training and validation graphs are required")
        if assignments is not None and scenes.keys() != assignments.keys():
            raise ValueError(f"{name}: store scene IDs differ from the frozen split")
        if fixed is not None and validation_ids != fixed:
            raise ValueError(f"{name}: missing frozen validation items")
        if fixed is None:
            val = _balanced_validation(val, count)
        if {r.method for r in train} != {r.method for r in val}:
            raise ValueError(f"{name}: training and validation must cover the same initializers")
        training.append(Graphs(train, training=True))
        validation.append(Graphs(val))
        names.append(name)
        quotas.append(quota)
    if not training:
        raise ValueError("At least one training store is required")
    return ConcatDataset(training), validation, names, quotas, fingerprint.hexdigest()


class CoverageSampler(Sampler):
    """Give each rank its quota and visit every record of a method before reshuffling."""

    def __init__(self, dataset, names, quotas, rank, world_size, seed):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Require world_size >= 1 and rank in [0, world_size)")
        if len(names) != len(dataset.datasets) or len(quotas) != len(names):
            raise ValueError("Each training store needs one name and one quota")
        if any(type(quota) is not int or quota < 1 for quota in quotas):
            raise ValueError("Training quotas must be positive integers")
        self.names, self.quotas = names, quotas
        self.rank, self.world_size, self.seed = rank, world_size, seed
        self.epoch = 1
        self.pools = []
        offset = 0
        for store in dataset.datasets:
            if not len(store):
                raise ValueError("Training stores cannot be empty")
            pools = defaultdict(list)
            for index, record in enumerate(store.records):
                pools[record.method].append(offset + index)
            self.pools.append(dict(sorted(pools.items())))
            offset += len(store)

    def __len__(self):
        return sum(self.quotas)

    def _quota(self, store, method_idx, epoch):
        n = len(self.pools[store])
        base, extra = divmod(self.quotas[store], n)
        return base + int((method_idx - (epoch - 1 + store)) % n < extra)

    def __iter__(self):
        if type(self.epoch) is not int or self.epoch < 1:
            raise ValueError("Sampler epochs start at one")
        selected = []
        for i, pools in enumerate(self.pools):
            for j, (method, pool) in enumerate(pools.items()):
                quota = self._quota(i, j, self.epoch)
                previous = sum(self._quota(i, j, e) for e in range(1, self.epoch))
                start = self.world_size * previous + self.rank * quota
                last_cycle = None
                for position in range(start, start + quota):
                    cycle, k = divmod(position, len(pool))
                    if cycle != last_cycle:
                        rng = torch.Generator().manual_seed(_stable_seed(self.seed, self.names[i], method, cycle))
                        order = torch.randperm(len(pool), generator=rng).tolist()
                        last_cycle = cycle
                    selected.append(pool[order[k]])
        rng = torch.Generator().manual_seed(_stable_seed(self.seed, "epoch_mix", self.epoch, self.rank))
        mix = torch.randperm(len(selected), generator=rng).tolist()
        return iter(selected[k] for k in mix)
