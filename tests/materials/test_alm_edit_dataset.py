import hashlib
import io
import json
import tarfile

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

pytest.importorskip("ase")
from transformers import AutoTokenizer

from src.data.alm_dataset import ALMEditDataset
from src.data.collate import MultimodalCollator

CHECKPOINT = "a" * 64
CELL = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]


def _struct(elements):
    return {"elements": elements, "lattice_mat": CELL, "cartesian": False,
            "coords": [[i / len(elements)] * 3 for i in range(len(elements))]}


def _tar(path, entries):
    with tarfile.open(path, "w") as archive:
        for name, payload in entries:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


def _shard(tmp_path, name, records, cached):
    source = tmp_path / f"{name}.tar"
    _tar(source, [(f"{i:012}.json", json.dumps({"record": r}).encode()) for i, r in enumerate(records)])
    if not cached:
        return source, None
    cache = tmp_path / f"{name}-cache"
    cache.mkdir()
    features = []
    for i, record in enumerate(records):
        data = io.BytesIO()
        np.save(data, np.ones((len(record["input_atoms_struct"]["elements"]), 256), np.float32))
        features.append((f"{i:012}.npy", data.getvalue()))
    _tar(cache / "features.tar", features)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    (cache / "manifest.json").write_text(json.dumps({
        "format": "alm-orbv3-node-features-v1", "complete": True,
        "model": "orb_v3_direct_20_omat", "checkpoint_sha256": CHECKPOINT,
        "structure_field": "input_atoms_struct", "feature_width": 256, "feature_dtype": "float32",
        "samples": len(records),
        "atoms": sum(len(r["input_atoms_struct"]["elements"]) for r in records),
        "source_sha256": digest(source), "features_sha256": digest(cache / "features.tar"),
    }))
    return source, cache


@pytest.fixture
def tokenizer():
    return AutoTokenizer.from_pretrained("tokenizers/prism-olmo-1b-omnimodal", local_files_only=True)


@pytest.fixture
def pairs(tmp_path):
    edit = {"user_prompt": "<atoms>\nDope this.", "assistant_anchor": "Structure: ",
            "input_atoms_struct": _struct(["Na", "Cl", "Cl"]), "atoms_struct": _struct(["Na", "Br"])}
    generate = {"user_prompt": "Generate NaCl.", "assistant_anchor": "Structure: ",
                "atoms_struct": _struct(["Na", "Cl"])}
    invalid = generate | {"atoms_struct": _struct(["Na"])}
    return [_shard(tmp_path, "doping", [edit], True), _shard(tmp_path, "csp", [invalid, generate], False)]


def _dataset(pairs, tokenizer, **overrides):
    kwargs = dict(checkpoint_sha256=CHECKPOINT, max_crystal_atoms=8, max_merged_length=2048,
                  rank=0, world_size=1, skip_invalid_targets=True) | overrides
    return ALMEditDataset(pairs, tokenizer, **kwargs)


def test_mixed_input_and_generation_buckets_collate_with_targets(pairs, tokenizer):
    loader = DataLoader(_dataset(pairs, tokenizer), batch_size=2, collate_fn=MultimodalCollator(tokenizer))
    batch = next(iter(loader))
    assert [len(c) for c in batch["crystal"]] == [3, 0]
    assert [t["atomic_numbers"].tolist() for t in batch["crystal_target"]] == [[11, 35], [11, 17]]
    first, second = (tokenizer.decode(row) for row in batch["text"])
    assert "<crystal_start><crystal_end>" in first and "<crystal_start>" not in second
    assert all(text.count("[atoms_7]") == 1 for text in (first, second))
    assert "text_labels" not in batch


def test_invalid_targets_require_explicit_skip(pairs, tokenizer):
    with pytest.raises(ValueError, match="csp.tar sample 000000000000.*more than one atom"):
        list(_dataset(pairs[1:], tokenizer, skip_invalid_targets=False))
    with pytest.raises(ValueError, match="explicitly"):
        _dataset(pairs, tokenizer, skip_invalid_targets=None)


def test_source_only_shards_reject_input_structures(tmp_path, tokenizer):
    record = {"user_prompt": "<atoms> edit", "assistant_anchor": "",
              "input_atoms_struct": _struct(["Na", "Cl"]), "atoms_struct": _struct(["Na", "Cl"])}
    with pytest.raises(ValueError, match="cached input crystal features"):
        list(_dataset([_shard(tmp_path, "atomtxt", [record], False)], tokenizer))


def test_partitions_whole_shards_across_ranks(pairs, tokenizer):
    counts = [len(list(_dataset(pairs, tokenizer, rank=r, world_size=2))) for r in range(2)]
    assert counts == [1, 1]
