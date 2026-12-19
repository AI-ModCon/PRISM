import hashlib
import io
import json
import tarfile

import numpy as np
import pytest
import torch

from src.data.alm_cached_shard import iter_cached_shard


CHECKPOINT = "a" * 64


def write_tar(path, entries):
    with tarfile.open(path, "w") as tar:
        for name, payload in entries:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def paired_shard(tmp_path):
    source, cache = tmp_path / "source.tar", tmp_path / "cache"
    cache.mkdir()
    samples, features = [], []
    for i, count in enumerate((2, 1)):
        key = f"{i:012}"
        record = {"source": "fixture", "record": {"input_atoms_struct": {"elements": ["H"] * count}}}
        samples.append((key + ".json", json.dumps(record).encode()))
        out = io.BytesIO()
        np.save(out, np.full((count, 256), i + 1, dtype=np.float32), allow_pickle=False)
        features.append((key + ".npy", out.getvalue()))
    write_tar(source, samples)
    write_tar(cache / "features.tar", features)
    manifest = {
        "format": "alm-orbv3-node-features-v1", "complete": True,
        "model": "orb_v3_direct_20_omat", "checkpoint_sha256": CHECKPOINT,
        "structure_field": "input_atoms_struct", "feature_width": 256,
        "feature_dtype": "float32", "samples": 2, "atoms": 3,
        "source_sha256": digest(source), "features_sha256": digest(cache / "features.tar"),
    }
    (cache / "manifest.json").write_text(json.dumps(manifest))
    return source, cache, manifest, features


def load(pair, **overrides):
    source, cache, _, _ = pair
    kwargs = {"structure_field": "input_atoms_struct", "checkpoint_sha256": CHECKPOINT}
    kwargs.update(overrides)
    return iter_cached_shard(source, cache, **kwargs)


def test_pairs_source_samples_with_cached_features(paired_shard):
    rows = list(load(paired_shard))
    assert [row[0] for row in rows] == ["000000000000", "000000000001"]
    assert [row[2].shape for row in rows] == [(2, 256), (1, 256)]
    assert rows[0][1]["record"]["input_atoms_struct"]["elements"] == ["H", "H"]
    assert torch.all(rows[1][2] == 2)


@pytest.mark.parametrize("overrides", [
    {"structure_field": "atoms"},
    {"structure_field": "atoms_struct"},
    {"checkpoint_sha256": "b" * 64},
])
def test_rejects_wrong_input_field_or_checkpoint(paired_shard, overrides):
    with pytest.raises(ValueError):
        list(load(paired_shard, **overrides))


def test_rejects_modified_feature_shard_before_yield(paired_shard):
    _, cache, _, _ = paired_shard
    with (cache / "features.tar").open("ab") as f:
        f.write(b"altered")
    with pytest.raises(ValueError, match="feature shard hash"):
        next(load(paired_shard))


def test_rejects_modified_source_shard_before_yield(paired_shard):
    source, _, _, _ = paired_shard
    with source.open("ab") as f:
        f.write(b"altered")
    with pytest.raises(ValueError, match="source shard hash"):
        next(load(paired_shard))


def test_rejects_reordered_features_even_with_matching_hash(paired_shard):
    _, cache, manifest, features = paired_shard
    write_tar(cache / "features.tar", list(reversed(features)))
    manifest["features_sha256"] = digest(cache / "features.tar")
    (cache / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="keys differ"):
        list(load(paired_shard))


def test_rejects_wrong_manifest_atom_count(paired_shard):
    _, cache, manifest, _ = paired_shard
    manifest["atoms"] = 4
    (cache / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="counts"):
        list(load(paired_shard))
