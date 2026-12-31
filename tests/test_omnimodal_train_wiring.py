"""Unit tests for omnimodal data.mixture_preset wiring into train.py and ZoneATrainer."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from omegaconf import OmegaConf

pytest.importorskip("transformers")
from transformers import AutoTokenizer

from src.config import ModelConfig, TrainingConfig
from src.data.collate import MultimodalCollator
from src.data.omnimodal_builder import (
    DreamExpressionDataset,
    Tulu3ParquetDataset,
    _InterleavedSciTSDataset,
    build_omnimodal_joint_loader,
)
from tools._launch_common import lookup_experiment
from tools.build_olmo_omnimodal_tokenizer import DESTINATION

pytestmark = pytest.mark.unit


def test_scits_interleaving_enforces_merged_budget_and_keeps_supervision(caplog):
    inner = [
        {"text": torch.tensor([1, 2, 3, 4, 5, 6]), "_prompt_len": 6},
        {"text": torch.tensor([1, 2, 3, 4, 5, 6]), "_prompt_len": 4},
        {"text": torch.tensor([1, 2, 3, 4, 5, 6]), "_prompt_len": 6,
         "time_series_target": torch.ones(1)},
    ]
    samples = list(_InterleavedSciTSDataset(inner, (90, 91), text_budget=6))
    assert len(samples) == 2
    assert samples[0]["text"].tolist() == [90, 91, 1, 2, 3, 4, 5, 6]
    assert samples[0]["text_labels"].tolist() == [-100, -100, -100, -100, -100, -100, 5, 6]
    assert len(samples[0]["text"]) - 2 + 4 == 10
    assert "no supervised answer tokens" in caplog.text
    assert list(_InterleavedSciTSDataset(
        [{"text": torch.arange(7), "_metadata": "too-long"}], (90, 91), text_budget=6
    )) == []
    assert "Skipping SciTS sample too-long" in caplog.text


def test_scits_loader_skips_raw_overflow_without_truncating_kept_text():
    from src.data.multi_webdataset import ModalityAwareWebDatasetWrapper

    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    wrapper = ModalityAwareWebDatasetWrapper.sample_transform(
        tokenizer, "time_series", model_config=SimpleNamespace(ts_projector="intern_s2_397b"),
        max_length=8,
    )
    texts = ["alpha " * n for n in (6, 7, 100)]
    raw_lengths = [len(tokenizer.encode(text)) for text in texts]
    assert raw_lengths[0] <= 7 < raw_lengths[-1]
    samples = [
        wrapper.transform_sample({"time_series": torch.ones(8), "text": text})
        for text in texts
    ]
    kept = list(_InterleavedSciTSDataset(samples, (50280, 50281), text_budget=7))
    assert len(kept) == sum(length <= 7 for length in raw_lengths)
    assert kept[0]["text"][2:].tolist() == tokenizer.encode(texts[0])


def test_scits_loader_uses_initialized_encoder_token_reservation(tmp_path, monkeypatch):
    from src.data import multi_webdataset

    (tmp_path / "text" / "shards").mkdir(parents=True)
    observed = {}

    class StubDataset:
        def __init__(self, **kwargs):
            observed.update(kwargs)

    monkeypatch.setattr(multi_webdataset, "ModalityAwareWebDatasetWrapper", StubDataset)
    cfg = OmegaConf.create({"data": {
        "mixture_config": "src/conf/data/omnimodal_mixture.yaml",
        "mixture_preset": "single_scits_qa", "scits_root": str(tmp_path),
    }})
    model_cfg = ModelConfig(
        modalities=["text", "time_series"], is_interleaved_qa=True,
        modality_start_end_token_indices={"time_series": (90, 91)},
        max_merged_seq_length=4096,
    )
    train_cfg = TrainingConfig(batch_size=1, seed=7)
    loader = build_omnimodal_joint_loader(
        cfg, model_cfg, train_cfg, None, lambda x: x,
        rank=0, world_size=1, ts_tokens_per_instance=251,
    )
    assert observed["max_length"] == 3846
    assert loader.source_loaders["scits_qa"].dataset.text_budget == 3845
    with pytest.raises(ValueError, match="initialized time-series encoder token count"):
        build_omnimodal_joint_loader(
            cfg, model_cfg, train_cfg, None, lambda x: x, rank=0, world_size=1,
        )


def test_config_yaml_declares_all_data_overrides_from_omnimodal_catalog():
    base_cfg = yaml.safe_load(Path("src/conf/config.yaml").read_text())
    assert "data" in base_cfg
    _, _, overrides = lookup_experiment(
        Path("experiments/omnimodal_training.yaml"), "PRISM-OMNIMODAL-1B-FROZEN"
    )
    data_keys = [k.split(".", 1)[1] for k in overrides if k.startswith("data.")]
    assert data_keys
    for key in data_keys:
        assert key in base_cfg["data"], f"Missing data.{key} in src/conf/config.yaml"


def test_core_loader_builds_all_five_bucket_routes(tmp_path, monkeypatch):
    import src.data.omnimodal_builder as builder

    created = []

    class StubDataset(torch.utils.data.IterableDataset):
        def __init__(self, *args, **kwargs):
            super().__init__()
            created.append(kwargs.get("task", kwargs.get("kind")))

        def __iter__(self):
            yield {"text": torch.tensor([1]), "text_labels": torch.tensor([1])}

    monkeypatch.setattr(builder, "ALMCoreStructureDataset", StubDataset)
    monkeypatch.setattr(builder, "ALMTextDataset", StubDataset)
    monkeypatch.setattr(builder, "_require_cached_shards", lambda *_: [("source", "cache")])
    monkeypatch.setattr(builder, "_narrative_eval_keys", lambda *_: {"narrative": {0}})
    cfg = OmegaConf.create({"data": {
        "mixture_config": "src/conf/data/omnimodal_mixture.yaml",
        "mixture_preset": "single_alm_core",
        "alm_root": str(tmp_path), "alm_orb_cache": str(tmp_path),
    }})
    model_cfg = ModelConfig(modalities=["text", "crystal"])
    train_cfg = TrainingConfig(batch_size=1, seed=7)
    loader = build_omnimodal_joint_loader(
        cfg, model_cfg, train_cfg, None, lambda batch: batch[0], rank=0, world_size=1,
    )
    assert set(created) == {"describe", "property_apps", "arxiv", "camel", "mascqa"}
    iterator = iter(loader)
    observed = [next(iterator) for _ in range(500)]
    assert {batch["_source_id"] for batch in observed} == {
        f"alm_core/{bucket}" for bucket in created
    }
    assert {batch["_task_id"] for batch in observed} == {"alm_core"}


def test_core_requires_every_expected_cache(tmp_path):
    from src.data.omnimodal_builder import _require_cached_shards

    source = tmp_path / "source"
    cache = tmp_path / "cache"
    source.mkdir()
    (source / "shard-000000.tar").touch()
    (source / "shard-000001.tar").touch()
    (cache / "shard-000000").mkdir(parents=True)
    (cache / "shard-000000" / "manifest.json").touch()
    with pytest.raises(FileNotFoundError, match="Missing 1 completed Orb caches"):
        _require_cached_shards(source, cache)


def test_tulu3_parquet_dataset_partitions_disjointly_and_filters_split(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows = [
        {
            "id": f"rec-{i}",
            "messages": [
                {"role": "user", "content": f"Question {i}?"},
                {"role": "assistant", "content": f"Answer {i}."},
            ],
            "source": "fixture",
        }
        for i in range(40)
    ]
    pq.write_table(pa.Table.from_pylist(rows), data_dir / "train-00000-of-00001.parquet")

    r0 = list(Tulu3ParquetDataset(tmp_path, tokenizer, max_length=256, rank=0, world_size=2, split="train", eval_fraction=0.1))
    r1 = list(Tulu3ParquetDataset(tmp_path, tokenizer, max_length=256, rank=1, world_size=2, split="train", eval_fraction=0.1))
    ev = list(Tulu3ParquetDataset(tmp_path, tokenizer, max_length=256, rank=0, world_size=1, split="eval", eval_fraction=0.1))
    assert len(r0) + len(r1) + len(ev) == 40
    assert len(r0) > 0 and len(r1) > 0
    # Supervised tokens are assistant-only across every yielded record.
    for item in r0[:2]:
        supervised = tokenizer.decode(item["text_labels"][item["text_labels"] != -100])
        assert supervised.startswith("Answer ") and supervised.endswith(tokenizer.eos_token)


@pytest.mark.parametrize("mixture_config", [None, "src/conf/data/omnimodal_mixture.yaml"])
def test_build_omnimodal_joint_loader_instantiates_only_enabled_source(tmp_path, monkeypatch, mixture_config):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    # Create a tiny DREAM fixture; leave all other dataset roots unset (None)
    # to prove single_dream_expr never touches unrelated sources.
    (tmp_path / "train.txt").write_text("ACGTACGT\t10.5\nTGCATGCA\t12.0\n", encoding="utf-8")

    class _StubDNATok:
        def __call__(self, seq, return_tensors="pt", padding="max_length", truncation=True, max_length=8):
            return {
                "input_ids": torch.ones(1, max_length, dtype=torch.long),
                "attention_mask": torch.ones(1, max_length, dtype=torch.long),
            }

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _StubDNATok())
    )

    cfg = OmegaConf.create({
        "data": {
            "mixture_config": mixture_config,
            "mixture_preset": "single_dream_expr",
            "sample_every": "microbatch",
            "dream_root": str(tmp_path),
            "alm_root": None,
            "alm_orb_cache": None,
            "scits_root": None,
            "kegg_root": None,
            "tulu3_root": None,
            "orb_checkpoint_sha256": "a" * 64,
        }
    })
    model_cfg = ModelConfig(
        modalities=["text", "dna"],
        modality_start_end_token_indices={"dna_reference": (50, 51)},
        max_dna_length=8,
    )
    train_cfg = TrainingConfig(batch_size=2, gradient_accumulation_steps=2, seed=7)
    loader = build_omnimodal_joint_loader(
        cfg, model_cfg, train_cfg, tokenizer, MultimodalCollator(tokenizer), rank=0, world_size=1
    )
    batch = next(iter(loader))
    assert batch["_task_id"] == "dream_expr"
    assert batch["_source_id"] == "dream_expr"
    assert batch["dna"]["dna_reference"][0].shape == (2, 8)
    assert batch["dna_expression_target"].shape == (2, 1)


def test_build_omnimodal_joint_loader_kegg_qa_partitions_and_collates(tmp_path, monkeypatch):
    import datasets

    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    rows = [
        {
            "question": f"What disease is linked to variant {i}?",
            "answer": "Parkinson's disease" if i % 2 == 0 else "Cushing syndrome",
            "reasoning": f"Step 1: Variant {i} affects pathway.",
            "reference_sequence": "ACGTACGTACGT",
            "variant_sequence": "ACGTACGTACGG",
        }
        for i in range(6)
    ]
    kegg_dir = tmp_path / "kegg"
    datasets.Dataset.from_list(rows).save_to_disk(str(kegg_dir))

    class _StubDNATok:
        def __call__(self, seq, return_tensors="pt", padding="max_length", truncation=True, max_length=16):
            return {
                "input_ids": torch.full((1, max_length), 7, dtype=torch.long),
                "attention_mask": torch.ones(1, max_length, dtype=torch.long),
            }

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _StubDNATok())
    )

    cfg = OmegaConf.create({
        "data": {
            "mixture_config": "src/conf/data/omnimodal_mixture.yaml",
            "mixture_preset": "single_kegg_qa",
            "sample_every": "microbatch",
            "kegg_root": str(kegg_dir),
            "dream_root": None,
            "alm_root": None,
            "alm_orb_cache": None,
            "scits_root": None,
            "tulu3_root": None,
            "orb_checkpoint_sha256": "a" * 64,
        }
    })
    model_cfg = ModelConfig(
        modalities=["text", "dna"],
        modality_start_end_token_indices={
            "dna_reference": ("<dna_ref_start>", "<dna_ref_end>"),
            "dna_variant": ("<dna_var_start>", "<dna_var_end>"),
        },
        max_dna_length=16,
    )
    train_cfg = TrainingConfig(batch_size=2, gradient_accumulation_steps=1, seed=7)
    r0 = build_omnimodal_joint_loader(
        cfg, model_cfg, train_cfg, tokenizer, MultimodalCollator(tokenizer), rank=0, world_size=2
    )
    r1 = build_omnimodal_joint_loader(
        cfg, model_cfg, train_cfg, tokenizer, MultimodalCollator(tokenizer), rank=1, world_size=2
    )
    b0 = next(iter(r0))
    b1 = next(iter(r1))
    assert b0["_task_id"] == "kegg_qa" and b0["_source_id"] == "kegg_qa"
    assert b0["dna"]["dna_reference"]["input_ids"].shape == (2, 16)
    assert b0["dna"]["dna_variant"]["input_ids"].shape == (2, 16)
    # Prompt tokens (including DNA placeholders) are masked; assistant turn is supervised.
    decoded_target = tokenizer.decode(b0["text_labels"][0][b0["text_labels"][0] != -100])
    assert "<answer>parkinsons disease</answer>" in decoded_target
    decoded_full = tokenizer.decode(b0["text"][0])
    assert "<dna_ref_start><dna_ref_end>" in decoded_full
    assert "<dna_var_start><dna_var_end>" in decoded_full
    assert b0["answer"] != b1["answer"]
    helper = r0.source_loaders["kegg_qa"].dataset
    prompt, answer = helper.build_eval_prompt(rows[0])
    training_sample = next(iter(helper))
    prompt_ids = prompt["text"].squeeze(0)
    assert torch.equal(training_sample["text"][:len(prompt_ids)], prompt_ids)
    assert (training_sample["text_labels"][:len(prompt_ids)] == -100).all()
    assert answer == training_sample["answer"]
    assert prompt["dna"]["dna_reference"]["input_ids"].shape == (1, 16)
    assert "<answer>" not in tokenizer.decode(prompt_ids)
    # Merged length (text + 2*max_dna_length - 4 placeholder tokens) stays within max_merged_seq_length.
    assert int(b0["text"].shape[1]) + 2 * 16 - 4 <= 2048

    # Guard against max_merged_seq_length too small for two DNA spans.
    small_model_cfg = ModelConfig(
        modalities=["text", "dna"],
        modality_start_end_token_indices={
            "dna_reference": ("<dna_ref_start>", "<dna_ref_end>"),
            "dna_variant": ("<dna_var_start>", "<dna_var_end>"),
        },
        max_dna_length=1024,
        max_merged_seq_length=2048,
    )
    with pytest.raises(ValueError, match="too small for two DNA spans"):
        build_omnimodal_joint_loader(
            cfg, small_model_cfg, train_cfg, tokenizer, MultimodalCollator(tokenizer), rank=0, world_size=1
        )


def test_zone_a_save_checkpoint_final_writes_numeric_step(tmp_path):
    """save_checkpoint('final', global_step=N) must persist an integer step for resume."""
    import json
    from types import SimpleNamespace

    from src.training.trainer_zone_a import ZoneATrainer

    saved_dirs = []

    class _StubAccelerator:
        is_main_process = True

        def print(self, *_args, **_kwargs):
            pass

        def save_state(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            saved_dirs.append(path)

        def unwrap_model(self, model):
            return model

    trainer = ZoneATrainer.__new__(ZoneATrainer)
    trainer.config = SimpleNamespace(output_dir=str(tmp_path), lora_enabled=False)
    trainer.accelerator = _StubAccelerator()
    trainer.model = SimpleNamespace(global_step=6)

    trainer.save_checkpoint("final", global_step=6)

    state_file = tmp_path / "step_final" / "training_state.json"
    assert state_file.exists()
    data = json.loads(state_file.read_text(encoding="utf-8"))
    assert data["step"] == 6
    assert data["tag"] == "final"


@pytest.mark.parametrize("fails", [False, True])
def test_zone_a_kegg_eval_reuses_aurora_metrics_and_restores_mode(tmp_path, monkeypatch, fails):
    from applications.bioreason import eval_kegg_aurora
    from src.training.trainer_zone_a import ZoneATrainer

    model = torch.nn.Linear(1, 1)
    trainer = ZoneATrainer.__new__(ZoneATrainer)
    trainer.model = model
    trainer._unwrap_model = lambda: model
    trainer.config = TrainingConfig(kegg_eval_max_examples=1)
    trainer.accelerator = SimpleNamespace(is_main_process=True, print=lambda *args: None)
    trainer._kegg_eval_dataset = [{"answer": "disease"}]
    model.backbone_tokenizer = None
    called = []

    def evaluate(unwrapped, cfg, dataset, **kwargs):
        assert unwrapped is model and not model.training
        assert dataset == trainer._kegg_eval_dataset
        called.append(kwargs)
        if fails:
            raise RuntimeError("generation failed")
        return dict.fromkeys(
            ("accuracy", "n", "precision_macro", "recall_macro", "f1_macro",
             "f1_weighted", "format_rate", "forced_answer_rate", "majority_baseline"), 1
        )

    monkeypatch.setattr(eval_kegg_aurora, "evaluate", evaluate)
    if fails:
        with pytest.raises(RuntimeError, match="generation failed"):
            trainer.run_kegg_eval(1)
    else:
        trainer.run_kegg_eval(1)
    assert model.training
    assert called


def test_zone_a_kegg_eval_rejects_training_only_dataset(monkeypatch):
    import datasets
    from src.training.trainer_zone_a import ZoneATrainer

    trainer = ZoneATrainer.__new__(ZoneATrainer)
    trainer.config = TrainingConfig()
    trainer.accelerator = SimpleNamespace(is_main_process=True, print=lambda *args: None)
    trainer._unwrap_model = lambda: None
    trainer._kegg_eval_dataset = None
    monkeypatch.delenv("PRISM_KEGG_EVAL_ROOT", raising=False)
    monkeypatch.setattr(datasets, "load_from_disk", lambda root: datasets.Dataset.from_list([{"answer": "disease"}]))
    with pytest.raises(ValueError, match="training data is not a fallback"):
        trainer.run_kegg_eval(1)
