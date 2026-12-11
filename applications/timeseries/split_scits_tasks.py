#!/usr/bin/env python3
"""Split converted SciTS shards by numerical-target presence, preserving splits."""

from __future__ import annotations

import argparse
import json
import shutil
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import webdataset as wds


def split_scits_tasks(
    source: Path, output: Path, samples_per_shard: int = 1000
) -> dict[str, dict[str, Any]]:
    if samples_per_shard <= 0:
        raise ValueError("samples_per_shard must be positive")
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if source == output or source in output.parents:
        raise ValueError("Output must be outside the source dataset")
    paths = {
        split: sorted((source / split).glob("*.tar"))
        for split in ("shards", "val_shards")
    }
    if not paths["shards"]:
        raise ValueError(f"No training shards under {source / 'shards'}")
    output.mkdir(parents=True)
    manifests = {
        task: {
            "dataset": f"scits_{task}", "source": str(source),
            "samples_per_shard": samples_per_shard,
            "sample_ext": "ts.npy", "text_ext": "text", "meta_ext": "meta.json",
        }
        for task in ("text", "numerical")
    }
    seen = set()
    for split, shard_paths in paths.items():
        writers = {}
        shard_counts = {task: {} for task in manifests}
        with ExitStack() as stack:
            for task in manifests:
                (output / task / split).mkdir(parents=True)
            stream = wds.tarfile_to_samples(handler=wds.reraise_exception)(
                {"url": str(path)} for path in shard_paths
            )
            for sample in stream:
                key = sample["__key__"]
                if not {"ts.npy", "text", "meta.json"}.issubset(sample):
                    raise ValueError(f"Incomplete SciTS sample: {key}")
                metadata = json.loads(sample["meta.json"])
                task_id = metadata.get("task_id")
                qualified_key = f"{task_id}__{key}" if task_id else key
                identity = (task_id, key)
                if identity in seen:
                    raise ValueError(f"Duplicate sample ID across source shards/splits: {qualified_key}")
                seen.add(identity)
                target = metadata.get("gt_ts")
                target_path = target.get("path") if isinstance(target, dict) else target
                if target_path and "gt_ts.npy" not in sample:
                    raise ValueError(f"Sample {key} declares a missing numerical target")
                if "gt_ts_mask.npy" in sample and "gt_ts.npy" not in sample:
                    raise ValueError(f"Sample {key} has a target mask without a target")
                task = "numerical" if "gt_ts.npy" in sample else "text"
                if task not in writers:
                    writers[task] = stack.enter_context(wds.ShardWriter(
                        str(output / task / split / f"scits-{task}-%06d.tar"),
                        maxcount=samples_per_shard, verbose=0, encoder=False,
                    ))
                writer = writers[task]
                payloads = {
                    name: payload for name, payload in sample.items()
                    if name == "__key__" or not name.startswith("__")
                }
                payloads["__key__"] = qualified_key
                writer.write(payloads)
                shard_name = Path(writer.fname).name
                counts = shard_counts[task]
                counts[shard_name] = counts.get(shard_name, 0) + 1
        for task, counts in shard_counts.items():
            manifests[task][split] = [
                {"name": name, "samples": count,
                 "size_bytes": (output / task / split / name).stat().st_size}
                for name, count in counts.items()
            ]
            label = "train" if split == "shards" else "val"
            manifests[task][f"{label}_samples"] = sum(counts.values())
            manifests[task][f"num_{label}_shards"] = len(counts)
    for task, manifest in manifests.items():
        manifest["total_samples"] = manifest["train_samples"] + manifest["val_samples"]
        manifest["num_shards"] = manifest["num_train_shards"]
        (output / task / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    validation = output / "val_shards"
    validation.mkdir()
    for path in paths["val_shards"]:
        shutil.copyfile(path, validation / path.name)
    return manifests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--samples-per-shard", type=int, default=1000)
    args = parser.parse_args()
    manifests = split_scits_tasks(args.source, args.output_dir, args.samples_per_shard)
    print(json.dumps(manifests, indent=2))


if __name__ == "__main__":
    main()