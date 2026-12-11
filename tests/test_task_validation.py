import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.unit


def _array_bytes(values):
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(values), allow_pickle=False)
    return buffer.getvalue()


def _add(archive, name, payload):
    from applications.timeseries.convert_scits_to_webdataset import TarShardWriter

    TarShardWriter._add_bytes(archive, name, payload)


def _source(root):
    """Unsplit SciTS-style dataset with one text and one numerical val sample."""
    root.mkdir()
    manifests = {}
    for split, records in {
        "shards": [("mcq", False), ("forecasting", True)],
        "val_shards": [("val-text", False), ("val-imputation", True)],
    }.items():
        (root / split).mkdir()
        with tarfile.open(root / split / "scits-000000.tar", "w") as archive:
            for key, numerical in records:
                _add(archive, f"{key}.ts.npy", _array_bytes([1.0, 2.0]))
                _add(archive, f"{key}.text", b"prompt" if numerical else b"Question: Q\nAnswer: A")
                _add(archive, f"{key}.meta.json", json.dumps({"id": key, "task_type": key}).encode())
                if numerical:
                    _add(archive, f"{key}.gt_ts.npy", _array_bytes([3.0]))
                    _add(archive, f"{key}.gt_ts_mask.npy", _array_bytes([True]))
        manifests[split] = [{"name": "scits-000000.tar", "samples": len(records)}]
    (root / "manifest.json").write_text(json.dumps(manifests))
    return root


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, return_tensors=None, padding=False, truncation=True, max_length=None):
        ids = torch.tensor([2 + (ord(c) % 50) for c in text][:max_length], dtype=torch.long)
        return type("Encoded", (), {"input_ids": ids.unsqueeze(0)})

    def __len__(self):
        return 64


class _Model(torch.nn.Module):
    """Loss 1.0 for text-only batches, 3.0 for batches with forecast targets."""

    def forward(self, batch, labels=None):
        has_target = "time_series_target" in batch
        self.last_loss_components = {
            "time_series" if has_target else "text": (torch.tensor(3.0 if has_target else 1.0), torch.tensor(2))
        }
        return None, torch.tensor(3.0 if has_target else 1.0)


@pytest.fixture
def split_root(tmp_path):
    from applications.timeseries.split_scits_tasks import split_scits_tasks

    root = tmp_path / "split"
    split_scits_tasks(_source(tmp_path / "input"), root, samples_per_shard=1)
    return root


def _config():
    return yaml.safe_load((ROOT / "src/conf/data/scits_task_mixture.yaml").read_text())


@pytest.mark.parametrize("groups", ["scits_text0", "scits_text100", "scits_tasks"])
def test_discovery_includes_zero_weight_sources(split_root, groups):
    from src.training.validation import discover_validation_sources

    sources = discover_validation_sources(_config(), groups, str(split_root))
    assert set(sources) == {"scits_text", "scits_numerical"}
    assert all(src["shards"] and src["val_samples"] == 1 for src in sources.values())


def test_task_loader_uses_training_transform_and_loss(split_root):
    from src.training.validation import (
        build_task_validation_loader,
        discover_validation_sources,
        evaluate_loss,
    )

    sources = discover_validation_sources(_config(), "scits_tasks", str(split_root))
    results = {}
    for name, src in sources.items():
        loader = build_task_validation_loader(src["shards"], _Tokenizer(), None, batch_size=2)
        batches = list(loader)
        assert len(batches) == 1
        if name == "scits_numerical":
            assert "time_series_target" in batches[0]
            assert "time_series_history_mean" in batches[0]
        else:
            assert "time_series_target" not in batches[0]
        results[name] = evaluate_loss(_Model(), loader, "cpu")
    assert results["scits_text"]["loss"] == 1.0
    assert results["scits_numerical"]["loss"] == 3.0
    assert results["scits_numerical"]["samples"] == 1
    assert results["scits_numerical"]["components"] == {"time_series": {"mean": 3.0, "count": 2.0}}


def test_strided_subset_is_disjoint_and_repeatable(tmp_path):
    from src.data.multi_webdataset import ModalityAwareWebDatasetWrapper
    from src.training.validation import TaskValidationDataset, subset_stride

    shard = tmp_path / "val.tar"
    with tarfile.open(shard, "w") as archive:
        for i in range(10):
            _add(archive, f"s{i}.ts.npy", _array_bytes([float(i)]))
            _add(archive, f"s{i}.text", b"Question: Q\nAnswer: A")
            _add(archive, f"s{i}.meta.json", f'{{"id": "s{i}"}}'.encode())
    transform = ModalityAwareWebDatasetWrapper.sample_transform(_Tokenizer(), "time_series")

    def ids(offset, stride):
        return [s["_metadata"] for s in TaskValidationDataset([str(shard)], transform, offset, stride)]

    assert ids(0, 3) == ids(0, 3) == ["[time_series] s0", "[time_series] s3", "[time_series] s6", "[time_series] s9"]
    assert not set(ids(0, 2)) & set(ids(1, 2))
    assert subset_stride(1760, 16) == 110
    assert subset_stride(None, 16) == subset_stride(10, 16) == 1
