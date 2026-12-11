import io
import json
import shutil
import subprocess
import sys
import tarfile
from itertools import islice
from pathlib import Path

import pytest
import numpy as np
import webdataset as wds
import yaml

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.unit


def _array_bytes(values):
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(values), allow_pickle=False)
    return buffer.getvalue()


def _source(root):
    from applications.timeseries.convert_scits_to_webdataset import TarShardWriter

    root.mkdir()
    manifests = {}
    for split, records in {
        "shards": [("mcq", False), ("classification", False),
                   ("forecasting", True), ("imputation", True), ("synthesize", True)],
        "val_shards": [("val-text", False), ("val-imputation", True)],
    }.items():
        directory = root / split
        directory.mkdir()
        with tarfile.open(directory / "scits-000000.tar", "w") as archive:
            for key, numerical in records:
                payloads = {
                    "ts.npy": _array_bytes([1.0, 2.0]),
                    "text": b"prompt" if numerical else b"Question: Q\nAnswer: A",
                    "meta.json": json.dumps({"id": key, "task_type": key}).encode(),
                }
                if numerical:
                    payloads.update({"gt_ts.npy": _array_bytes([3.0]),
                                     "gt_ts_mask.npy": _array_bytes([True])})
                for suffix, payload in payloads.items():
                    TarShardWriter._add_bytes(archive, f"{key}.{suffix}", payload)
        manifests[split] = [{"name": "scits-000000.tar", "samples": len(records)}]
    (root / "manifest.json").write_text(json.dumps(manifests))
    return root


def _samples(root, split):
    urls = [str(path) for path in sorted((root / split).glob("*.tar"))]
    return {sample["__key__"]: sample for sample in
            wds.tarfile_to_samples()([{"url": url} for url in urls])}


def test_split_preserves_payloads_and_original_validation_membership(tmp_path):
    from applications.timeseries.split_scits_tasks import split_scits_tasks

    source = _source(tmp_path / "input")
    output = tmp_path / "output"
    result = split_scits_tasks(source, output, samples_per_shard=1)
    assert result["text"]["train_samples"] == 2
    assert result["numerical"]["train_samples"] == 3
    assert result["text"]["val_samples"] == 1
    assert result["numerical"]["val_samples"] == 1
    for split in ("shards", "val_shards"):
        before = _samples(source, split)
        text = _samples(output / "text", split)
        numerical = _samples(output / "numerical", split)
        assert not text.keys() & numerical.keys()
        assert text.keys() | numerical.keys() == before.keys()
        for key, sample in {**text, **numerical}.items():
            for suffix, payload in before[key].items():
                if not suffix.startswith("__"):
                    assert sample[suffix] == payload
        assert all("gt_ts.npy" in sample for sample in numerical.values())
        assert all("gt_ts.npy" not in sample for sample in text.values())
    assert _samples(output, "val_shards").keys() == _samples(source, "val_shards").keys()
    with pytest.raises(FileExistsError):
        split_scits_tasks(source, output)


@pytest.mark.parametrize("shard_size", [0, -1])
def test_split_rejects_invalid_shard_size_before_writing(tmp_path, shard_size):
    from applications.timeseries.split_scits_tasks import split_scits_tasks

    with pytest.raises(ValueError):
        split_scits_tasks(tmp_path / "missing", tmp_path / "output", shard_size)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("percent", [0, 25, 50, 75, 100])
def test_data_presets_enforce_endpoints_and_sampling_frequencies(percent):
    from src.data.multi_webdataset import get_datasets_for_groups, normalize_weights

    config = yaml.safe_load((ROOT / "src/conf/data/scits_task_mixture.yaml").read_text())
    sources = normalize_weights(get_datasets_for_groups(config, f"scits_text{percent}"))
    fractions = {source["name"]: source["normalized_weight"] for source in sources}
    assert fractions.get("scits_text", 0) == percent / 100
    assert fractions.get("scits_numerical", 0) == 1 - percent / 100
    def repeated(name):
        while True:
            yield name
    mixed = wds.RandomMix([repeated(source["name"]) for source in sources],
                          [source["normalized_weight"] for source in sources])
    observed = list(islice(iter(mixed), 20000))
    assert abs(observed.count("scits_text") / len(observed) - percent / 100) < 0.02


def test_wrapper_prints_matching_data_preset_for_both_backbones(tmp_path):
    from applications.timeseries.split_scits_tasks import split_scits_tasks

    root = tmp_path / "split"
    split_scits_tasks(_source(tmp_path / "input"), root)
    result = subprocess.run(
        [sys.executable, str(ROOT / "applications/timeseries/launch_scits_task_mixture.py"),
         "--dataset-root", str(root), "--backbones", "qwen,olmo",
         "--regimes", "PROJECTOR", "--text-percent", "0,50,100",
         "--seeds", "0,1", "--sweep-id", "test-study", "--print"],
        capture_output=True, text=True, check=True,
    )
    commands = result.stdout.strip().splitlines()
    assert len(commands) == 12
    assert all("--dataset-groups scits_text" in command for command in commands)
    assert all("--val-shards-dir" in command for command in commands)
    assert all("--webdataset-dir" not in command for command in commands)
    assert all("--queue R8914313" in command for command in commands)
    assert all("--project GenesisHackathonOct26" in command for command in commands)
    assert all("--walltime 12:00:00" in command for command in commands)
    assert any("OLMO-1B-SCITS-TASK-MIXTURE-PROJECTOR-TEXT100" in command for command in commands)
    assert any("system.seed=1" in command for command in commands)


def test_split_rejects_cross_split_duplicate_ids(tmp_path):
    from applications.timeseries.split_scits_tasks import split_scits_tasks

    source = _source(tmp_path / "input")
    shutil.copyfile(source / "shards/scits-000000.tar", source / "val_shards/scits-000000.tar")
    with pytest.raises(ValueError, match="Duplicate sample ID"):
        split_scits_tasks(source, tmp_path / "output")


def test_split_namespaces_task_local_ids_without_changing_metadata(tmp_path):
    from applications.timeseries.convert_scits_to_webdataset import TarShardWriter
    from applications.timeseries.split_scits_tasks import split_scits_tasks

    source = tmp_path / "input"
    for split, task_ids in (("shards", ["BIU03", "PHU01"]),
                            ("val_shards", ["ASU03"])):
        directory = source / split
        directory.mkdir(parents=True)
        for task_id in task_ids:
            with tarfile.open(directory / f"{task_id}.tar", "w") as archive:
                for suffix, payload in {
                    "ts.npy": _array_bytes([1.0]), "text": b"Answer: A",
                    "meta.json": json.dumps({"id": "12589", "task_id": task_id}).encode(),
                }.items():
                    TarShardWriter._add_bytes(archive, f"12589.{suffix}", payload)
    output = tmp_path / "output"
    result = split_scits_tasks(source, output)
    assert result["text"]["train_samples"] == 2
    assert result["text"]["val_samples"] == 1
    samples = _samples(output / "text", "shards")
    assert set(samples) == {"BIU03__12589", "PHU01__12589"}
    assert all(json.loads(sample["meta.json"])["id"] == "12589" for sample in samples.values())
    shutil.copyfile(source / "shards/BIU03.tar", source / "val_shards/BIU03.tar")
    with pytest.raises(ValueError, match="Duplicate sample ID"):
        split_scits_tasks(source, tmp_path / "duplicate-output")


def test_launcher_dry_run_wires_multisource_training_and_fixed_validation(tmp_path):
    from applications.timeseries.split_scits_tasks import split_scits_tasks

    dataset_root = tmp_path / "split"
    split_scits_tasks(_source(tmp_path / "input"), dataset_root)
    cache = tmp_path / "hf_hub"
    cache.mkdir()
    result = subprocess.run([
        sys.executable, str(ROOT / "tools/launch_aurora_web.py"),
        "--file", str(ROOT / "experiments/LLM_timeseries_scaling.yaml"),
        "--design", "PRISM-QWEN3-0-6B-SCITS-TASK-MIXTURE-PROJECTOR-TEXT50",
        "--id", "TEST-MIXTURE", "--prism-dir", str(ROOT),
        "--dataset-config", str(ROOT / "src/conf/data/scits_task_mixture.yaml"),
        "--dataset-root", str(dataset_root), "--dataset-groups", "scits_text50",
        "--val-shards-dir", str(dataset_root / "val_shards"),
        "--queue", "R8914313", "--project", "GenesisHackathonOct26",
        "--walltime", "12:00:00",
        "--shared-hf-home", str(cache), "--batch", "--dry-run",
    ], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    scripts = list((tmp_path / "jobs").glob("*.sh"))
    assert len(scripts) == 1
    script = scripts[0].read_text()
    assert "#PBS -q R8914313" in script
    assert "#PBS -A GenesisHackathonOct26" in script
    assert "#PBS -l walltime=12:00:00" in script
    assert 'export USE_MULTI_DATASET=1' in script
    assert 'export DATASET_GROUPS="scits_text50"' in script
    assert f'export PRISM_VAL_SHARDS_DIR="{dataset_root / "val_shards"}"' in script
    assert "--val-shards-dir=" not in script


@pytest.mark.parametrize("percent", [0, 50, 100])
def test_real_loader_decodes_split_sources_at_requested_mixture(tmp_path, percent):
    from applications.timeseries.split_scits_tasks import split_scits_tasks
    from src.data.multi_webdataset import MultiWebDataset

    dataset_root = tmp_path / "split"
    split_scits_tasks(_source(tmp_path / "input"), dataset_root, samples_per_shard=1)
    config = yaml.safe_load((ROOT / "src/conf/data/scits_task_mixture.yaml").read_text())
    loader = MultiWebDataset(
        config=config, groups=f"scits_text{percent}", daos_mount=str(dataset_root),
        modality="time_series", world_size=1, rank=0, shuffle_buffer=1,
    )
    samples = list(islice(iter(loader), 2000))
    assert len(samples) == 2000
    numerical = sum("time_series_target" in sample for sample in samples)
    assert abs(numerical / len(samples) - (1 - percent / 100)) < 0.04
    assert all(sample["time_series"].shape == (2,) for sample in samples)