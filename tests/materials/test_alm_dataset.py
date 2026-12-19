import hashlib
import io
import json
import tarfile

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.alm_dataset import CachedALMLLM4MatDataset
from src.data.collate import MultimodalCollator


CHECKPOINT = "a" * 64


def _tar(path, entries):
    with tarfile.open(path, "w") as archive:
        for name, payload in entries:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


@pytest.fixture
def shard_pairs(tmp_path):
    pairs = []
    for shard in range(4):
        source = tmp_path / f"source-{shard}.tar"
        cache = tmp_path / f"cache-{shard}"
        cache.mkdir()
        records, features = [], []
        for index in range(2):
            key = f"{index:012}"
            record = {
                "record": {
                    "cif_structure": "fixture",
                    "description": f"Crystal {shard}-{index}.",
                    "Ef_per_atom": str(shard + index / 2),
                }
            }
            records.append((key + ".json", json.dumps(record).encode()))
            data = io.BytesIO()
            np.save(data, np.ones((index + 1, 256), dtype=np.float32), allow_pickle=False)
            features.append((key + ".npy", data.getvalue()))
        feature_path = cache / "features.tar"
        _tar(source, records)
        _tar(feature_path, features)
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = {
            "format": "alm-orbv3-node-features-v1", "complete": True,
            "model": "orb_v3_direct_20_omat", "checkpoint_sha256": CHECKPOINT,
            "structure_field": "cif_structure", "feature_width": 256,
            "feature_dtype": "float32", "samples": 2, "atoms": 3,
            "source_sha256": digest(source), "features_sha256": digest(feature_path),
        }
        (cache / "manifest.json").write_text(json.dumps(manifest))
        pairs.append((source, cache))
    return pairs


@pytest.fixture
def tokenizer():
    return AutoTokenizer.from_pretrained("tokenizers/prism-olmo-1b-omnimodal", local_files_only=True)


def _dataset(pairs, tokenizer, **overrides):
    kwargs = {
        "task": "describe", "checkpoint_sha256": CHECKPOINT,
        "max_crystal_atoms": 8, "max_merged_length": 2048,
        "rank": 0, "world_size": 1,
    }
    kwargs.update(overrides)
    return CachedALMLLM4MatDataset(pairs, tokenizer, **kwargs)


def test_formats_verified_examples_for_collation(shard_pairs, tokenizer):
    dataset = _dataset(shard_pairs[:1], tokenizer)
    batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=MultimodalCollator(tokenizer))))
    assert [len(atoms) for atoms in batch["crystal"]] == [1, 2]
    decoded = [
        tokenizer.decode(row[row != -100]) for row in batch["text_labels"]
    ]
    assert decoded == ["Crystal 0-0.<|im_end|>", "Crystal 0-1.<|im_end|>"]

    property_dataset = _dataset(shard_pairs[:1], tokenizer, task="property", property_name="Ef_per_atom")
    item = next(iter(property_dataset))
    assert tokenizer.decode(item["text_labels"][item["text_labels"] != -100]) == (
        '{"Ef_per_atom": 0.0}<|im_end|>'
    )


def test_partition_is_disjoint_across_ranks_and_workers(shard_pairs, tokenizer):
    outputs = []
    for rank in range(2):
        dataset = _dataset(shard_pairs, tokenizer, rank=rank, world_size=2)
        loader = DataLoader(dataset, batch_size=None, num_workers=2)
        outputs.extend(
            tokenizer.decode(item["text_labels"][item["text_labels"] != -100])
            for item in loader
        )
    expected = {f"Crystal {shard}-{index}.<|im_end|>" for shard in range(4) for index in range(2)}
    assert len(outputs) == len(expected)
    assert set(outputs) == expected


def test_rejects_duplicate_or_insufficient_partitions(shard_pairs, tokenizer):
    with pytest.raises(ValueError, match="unique"):
        _dataset([shard_pairs[0], shard_pairs[0]], tokenizer)
    dataset = _dataset(shard_pairs[:1], tokenizer, rank=0, world_size=2)
    with pytest.raises(ValueError, match="at least 2 shard pairs"):
        list(dataset)


def test_surfaces_bad_records_and_cache_corruption(shard_pairs, tokenizer):
    dataset = _dataset(shard_pairs[:1], tokenizer, task="property", property_name="missing")
    with pytest.raises(ValueError, match="sample 000000000000.*finite number"):
        list(dataset)
    with (shard_pairs[0][1] / "features.tar").open("ab") as f:
        f.write(b"altered")
    with pytest.raises(ValueError, match="feature shard hash"):
        list(_dataset(shard_pairs[:1], tokenizer))


def test_checks_manifest_counts_when_shard_is_exhausted(shard_pairs, tokenizer):
    manifest_path = shard_pairs[0][1] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["samples"] = 3
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest counts"):
        list(_dataset(shard_pairs[:1], tokenizer))
