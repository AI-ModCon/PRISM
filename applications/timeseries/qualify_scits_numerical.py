#!/usr/bin/env python3
"""Verify numerical SciTS shards against source files and add history layout metadata.

Run as a module. The destination must not exist; a failed run leaves an
``.incomplete`` directory instead of publishing a partially qualified dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import webdataset as wds

from applications.timeseries.convert_scits_to_webdataset import _load_series_from_file


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array(payload: bytes) -> np.ndarray:
    return np.load(io.BytesIO(payload), allow_pickle=False)


def qualify_sample(sample: dict) -> tuple[dict, str, int]:
    key = sample["__key__"]
    required = ("ts.npy", "text", "meta.json", "gt_ts.npy", "gt_ts_mask.npy")
    missing = [field for field in required if field not in sample]
    if missing:
        raise ValueError(f"{key}: missing fields {missing}")
    metadata = json.loads(sample["meta.json"])
    root = Path(metadata["source"])
    values, observed = _load_series_from_file(root / metadata["source_path"], return_mask=True)
    channels = 1 if values.ndim == 1 else values.shape[1]
    has_mask = not bool(observed.all())
    expected = values
    if has_mask:
        expected = np.concatenate(
            (values.reshape(len(values), channels),
             observed.reshape(len(values), channels).astype(np.float32)),
            axis=1,
        )
    if not np.array_equal(_array(sample["ts.npy"]), expected):
        raise ValueError(f"{key}: history differs from its source values or observation mask")
    target_path = metadata["gt_ts"]
    if isinstance(target_path, dict):
        target_path = target_path["path"]
    target, target_mask = _load_series_from_file(root / target_path, return_mask=True)
    if not np.array_equal(_array(sample["gt_ts.npy"]), target):
        raise ValueError(f"{key}: target differs from its source")
    if not np.array_equal(_array(sample["gt_ts_mask.npy"]), target_mask):
        raise ValueError(f"{key}: target validity mask differs from its source")
    task = metadata["task_type"]
    if task == "imputation" and (values.shape != target.shape or not has_mask):
        raise ValueError(f"{key}: imputation history and target masks are not aligned")
    for field, value in (
        ("history_value_channels", channels),
        ("history_has_observation_mask", has_mask),
    ):
        if field in metadata and metadata[field] != value:
            raise ValueError(f"{key}: existing {field} disagrees with source")
        metadata[field] = value
    result = dict(sample)
    result["meta.json"] = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    return result, task, int((~observed).sum())


def _qualify_shard(src: Path, out: Path, expected_count: int) -> tuple:
    source_hash = _sha256(src)
    keys = set()
    counts = Counter()
    missing_cells = Counter()
    stream = wds.tarfile_to_samples(handler=wds.reraise_exception)([{"url": str(src)}])
    with wds.TarWriter(str(out), encoder=False) as writer:
        for sample in stream:
            key = sample["__key__"]
            if key in keys:
                raise ValueError(f"Duplicate SciTS sample key: {key}")
            keys.add(key)
            result, task, missing = qualify_sample(sample)
            writer.write({k: v for k, v in result.items() if not k.startswith("__") or k == "__key__"})
            counts[task] += 1
            missing_cells[task] += missing
    if len(keys) != expected_count or _sha256(src) != source_hash:
        raise ValueError(f"{src}: sample count or source hash changed")
    print(f"{src.parent.name}/{src.name}: {len(keys)} verified", flush=True)
    return keys, counts, missing_cells, source_hash, _sha256(out)


def qualify_dataset(source: Path, destination: Path, *, workers: int = 1) -> dict:
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    incomplete = destination.with_name(destination.name + ".incomplete")
    if destination.exists() or incomplete.exists():
        raise FileExistsError(f"Destination or incomplete output already exists: {destination}")
    if source == destination or source in destination.parents:
        raise ValueError("Destination must be outside the source dataset")
    manifest = json.loads((source / "manifest.json").read_text())
    incomplete.mkdir(parents=True)
    seen = set()
    audit = {}
    for split, manifest_key in (("shards", "shards"), ("val_shards", "val_shards")):
        entries = manifest[manifest_key]
        expected_names = {entry["name"] for entry in entries}
        actual_names = {path.name for path in (source / split).glob("*.tar")}
        if not entries or len(entries) != len(expected_names) or actual_names != expected_names:
            raise ValueError(f"{split}: shard files do not match the manifest")
        (incomplete / split).mkdir()
        counts = Counter()
        missing_cells = Counter()
        hashes = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _qualify_shard, source / split / entry["name"],
                    incomplete / split / entry["name"], entry["samples"],
                )
                for entry in entries
            ]
            for entry, future in zip(entries, futures):
                keys, shard_counts, shard_missing, source_hash, output_hash = future.result()
                if keys & seen:
                    raise ValueError(f"Duplicate SciTS sample keys across shards: {sorted(keys & seen)[:5]}")
                seen.update(keys)
                counts.update(shard_counts)
                missing_cells.update(shard_missing)
                entry["size_bytes"] = (incomplete / split / entry["name"]).stat().st_size
                hashes.append({"name": entry["name"], "source_sha256": source_hash, "output_sha256": output_hash})
        expected_count = manifest["train_samples" if split == "shards" else "val_samples"]
        if sum(counts.values()) != expected_count:
            raise ValueError(f"{split}: sample total does not match the manifest")
        audit[split] = {
            "task_counts": dict(counts),
            "missing_history_cells": dict(missing_cells),
            "shards": hashes,
        }
    manifest["history_layout_qualification"] = {
        "source_manifest_sha256": _sha256(source / "manifest.json"),
        "source_dataset": str(source),
        "splits": audit,
    }
    (incomplete / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    incomplete.rename(destination)
    return manifest["history_layout_qualification"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(qualify_dataset(args.source, args.output, workers=args.workers), indent=2))


if __name__ == "__main__":
    main()
