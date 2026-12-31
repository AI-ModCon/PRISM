#!/usr/bin/env python3
"""Reformat MCQ samples in an existing split SciTS text dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
from typing import Any

import webdataset as wds
from applications.timeseries.convert_scits_to_webdataset import (
    DATASET_TO_TASK,
    MCQ_FORMAT,
    MCQ_INSTRUCTION,
    format_mcq_text,
)


def _samples(path: Path):
    return wds.tarfile_to_samples(handler=wds.reraise_exception)([{"url": str(path)}])


def _payload(sample: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in sample.items() if key == "__key__" or not key.startswith("__")}


def _formatted(sample: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    payload = _payload(sample)
    if not {"ts.npy", "text", "meta.json"}.issubset(payload):
        raise ValueError(f"Incomplete sample {payload['__key__']}")
    metadata = json.loads(payload["meta.json"])
    task_type = DATASET_TO_TASK.get(metadata.get("task_id"))
    if task_type == "mcq":
        if metadata.get("task_type") != "mcq":
            raise ValueError(f"Inconsistent task type for {payload['__key__']}")
        payload["text"] = format_mcq_text(payload["text"].decode("utf-8"), metadata.get("gt_result")).encode("utf-8")
        return payload, True
    if metadata.get("task_type") == "mcq":
        raise ValueError(f"Unknown MCQ task ID for {payload['__key__']}")
    return payload, False


def reformat(source: Path, output: Path) -> dict[str, Any]:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate directories")
    manifest_bytes = (source / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("mcq_format") == MCQ_FORMAT:
        raise ValueError("Source already uses this MCQ format")
    output.mkdir(parents=True)
    counts = {}
    for split in ("shards", "val_shards"):
        (output / split).mkdir()
        counts[split] = 0
        expected_names = {item["name"] for item in manifest[split]}
        if {path.name for path in (source / split).glob("*.tar")} != expected_names:
            raise ValueError(f"Manifest does not match {split} shards")
        for item in manifest[split]:
            old_path, new_path = source / split / item["name"], output / split / item["name"]
            count = 0
            with wds.TarWriter(str(new_path), encoder=False) as writer:
                for sample in _samples(old_path):
                    payload, changed = _formatted(sample)
                    writer.write(payload)
                    count += 1
                    counts[split] += changed
            if count != item["samples"]:
                raise ValueError(f"Unexpected sample count for {old_path}: {count}")
            for old, new in zip_longest(_samples(old_path), _samples(new_path)):
                if old is None or new is None or _formatted(old)[0] != _payload(new):
                    raise ValueError(f"Shard verification failed: {new_path}")
            item["size_bytes"] = new_path.stat().st_size
            print(f"Verified {new_path}: {count} samples", flush=True)
    manifest["mcq_format"] = MCQ_FORMAT
    manifest["mcq_instruction"] = MCQ_INSTRUCTION
    manifest["mcq_reformat"] = {
        "source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "samples_by_split": counts,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(reformat(args.source, args.output)["mcq_reformat"], indent=2))


if __name__ == "__main__":
    main()
