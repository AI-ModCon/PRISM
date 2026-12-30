import hashlib
import io
import json
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from applications.omnimodal.eval_alm_property import (
    evaluate,
    metrics,
    parse_prediction,
    property_prompt,
    train_baseline,
)
import applications.omnimodal.eval_alm_property as evaluator
from src.data.alm_tasks import format_alm_property


CHECKPOINT = "a" * 64


@pytest.fixture
def tokenizer():
    return AutoTokenizer.from_pretrained("tokenizers/prism-olmo-1b-omnimodal", local_files_only=True)


def _tar(path, entries):
    with tarfile.open(path, "w") as archive:
        for name, payload in entries:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def _shard(tmp_path, split, values, excluded=()):
    source = tmp_path / f"{split}.tar"
    cache = tmp_path / f"{split}-cache"
    cache.mkdir()
    records, features = [], []
    for index, value in enumerate(values):
        key = str(index)
        record = {
            "source": f"LLM4Mat-Bench/data/cantor_hea/{split}.csv",
            "source_index": index,
            "record": {"cif_structure": "fixture", "Ef_per_atom": value},
        }
        records.append((f"{key}.json", json.dumps(record).encode()))
        if key not in excluded:
            buffer = io.BytesIO()
            np.save(buffer, np.ones((2, 256), dtype=np.float32), allow_pickle=False)
            features.append((f"{key}.npy", buffer.getvalue()))
    _tar(source, records)
    _tar(cache / "features.tar", features)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "format": "alm-orbv3-node-features-v1", "complete": True,
        "model": "orb_v3_direct_20_omat", "checkpoint_sha256": CHECKPOINT,
        "structure_field": "cif_structure", "feature_width": 256, "feature_dtype": "float32",
        "samples": len(features), "atoms": 2 * len(features),
        "source_sha256": digest(source), "features_sha256": digest(cache / "features.tar"),
        "excluded": [{"key": key, "reason": "empty CIF"} for key in excluded],
    }
    (cache / "manifest.json").write_text(json.dumps(manifest))
    return source, cache


class Model:
    def __init__(self, tokenizer):
        self.backbone_tokenizer = tokenizer
        self.config = SimpleNamespace(max_crystal_atoms=8, max_merged_seq_length=512)
        self.calls = 0

    def predict(self, inputs, requested_outputs, decoder_kwargs):
        assert requested_outputs == ["text"]
        assert set(inputs) == {"text", "text_attention_mask", "crystal"}
        assert inputs["text_attention_mask"].all()
        assert "Ef_per_atom" in self.backbone_tokenizer.decode(inputs["text"][0])
        options = decoder_kwargs["text"]
        assert self.backbone_tokenizer.convert_tokens_to_ids("<|im_end|>") in options["eos_token_id"]
        self.calls += 1
        output = '{"Ef_per_atom": 2.5}<|im_end|>' if self.calls == 1 else "invalid"
        ids = self.backbone_tokenizer.encode(output, add_special_tokens=False)
        return SimpleNamespace(predictions={"text": torch.tensor([ids])})


def test_prompt_is_exact_training_prefix_and_never_uses_target(tokenizer):
    crystal = torch.ones(3, 256)
    trained = format_alm_property(
        {"Ef_per_atom": 345.0}, "Ef_per_atom", crystal, tokenizer,
        max_crystal_atoms=8, max_merged_length=512,
    )
    expected_end = int(torch.nonzero(trained["text_labels"] != -100)[0])
    prompt = property_prompt(tokenizer, "Ef_per_atom", crystal, max_atoms=8, max_length=512, max_new_tokens=20)
    torch.testing.assert_close(prompt, trained["text"][:expected_end])
    assert "345" not in tokenizer.decode(prompt)
    assert property_prompt(tokenizer, "Ef_per_atom", crystal, max_atoms=8, max_length=512, max_new_tokens=512) is None
    assert property_prompt(tokenizer, "Ef_per_atom", crystal, max_atoms=8, max_length=1, max_new_tokens=1) is None


@pytest.mark.parametrize("text", [
    "answer: 2", '{"Ef_per_atom": true}', '{"Ef_per_atom": NaN}',
    '{"Ef_per_atom": 1, "other": 2}', '{"Ef_per_atom": 1, "Ef_per_atom": 2}',
    '{"Ef_per_atom": "2"}', '{"Ef_per_atom": 1e999}',
])
def test_invalid_output_is_not_scored(text):
    assert parse_prediction(text, "Ef_per_atom") is None


def test_verified_cache_end_to_end_and_train_baseline(tmp_path, tokenizer):
    train, _ = _shard(tmp_path, "train", [1.0, 3.0, "missing"])
    heldout = _shard(tmp_path, "validation", [2.0, 4.0, "bad", 10.0], excluded=("3",))
    baseline, hashes = train_baseline([train], "cantor_hea", "Ef_per_atom")
    assert baseline == {"count": 2, "invalid_targets": 1, "mean": 2.0}
    assert hashes[0]["sha256"] == hashlib.sha256(train.read_bytes()).hexdigest()
    model = Model(tokenizer)
    records, complete = evaluate(
        model, [heldout], dataset="cantor_hea", split="validation",
        property_name="Ef_per_atom", checkpoint_sha256=CHECKPOINT, max_new_tokens=30,
        device=torch.device("cpu"), limit=None,
    )
    assert complete and model.calls == 2
    assert [r["status"] for r in records] == ["ok", "invalid_output", "invalid_target", "cache_excluded"]
    assert records[0]["stop_token"] == tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert not records[0]["token_limit_reached"]
    result = metrics(records, baseline["mean"])
    assert result["eligible_targets"] == 3 and result["valid_predictions"] == 1
    assert result["status_counts"] == {
        "cache_excluded": 1, "invalid_output": 1, "invalid_target": 1, "ok": 1,
    }
    assert result["coverage"] == pytest.approx(1 / 3)
    assert result["mae"] == result["rmse"] == 0.5
    assert result["baseline_mae"] == pytest.approx(10 / 3)
    assert result["baseline_mae_on_valid_predictions"] == 0


def test_limited_evaluation_is_marked_incomplete(tmp_path, tokenizer):
    heldout = _shard(tmp_path, "validation", [2.0, 4.0])
    records, complete = evaluate(
        Model(tokenizer), [heldout], dataset="cantor_hea", split="validation",
        property_name="Ef_per_atom", checkpoint_sha256=CHECKPOINT, max_new_tokens=30,
        device=torch.device("cpu"), limit=1,
    )
    assert len(records) == 1 and not complete


def test_released_predictions_use_same_strict_parser_and_metrics(tmp_path, tokenizer):
    heldout = _shard(tmp_path, "validation", [2.0, 4.0])

    class Released:
        def __init__(self):
            self.tokenizer = tokenizer
            self.calls = 0

        def predict_property(self, property_name, crystal, max_new_tokens):
            assert property_name == "Ef_per_atom"
            assert crystal.shape == (2, 256)
            self.calls += 1
            return {
                "output": '{"Ef_per_atom": 2.5}' if self.calls == 1 else "value 4",
                "generated_tokens": 5, "stop_token": 1, "token_limit_reached": False,
            }

    records, complete = evaluate(
        Released(), [heldout], dataset="cantor_hea", split="validation",
        property_name="Ef_per_atom", checkpoint_sha256=CHECKPOINT, max_new_tokens=30,
        device=torch.device("cpu"), limit=None, released=True,
    )
    assert complete and [r["status"] for r in records] == ["ok", "invalid_output"]
    assert metrics(records, 2.0)["coverage"] == 0.5


def test_released_core_adapter_emits_target_free_prompt(monkeypatch):
    from applications.omnimodal.released_alm import ReleasedCore

    class Tokenizer:
        eos_token_id = 9
        pad_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            assert messages == [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "<atoms>\nProperty name: formation_energy_per_atom."},
            ]
            assert kwargs["enable_thinking"] is False
            assert kwargs["return_dict"] is False
            return [1, 2]

        def convert_tokens_to_ids(self, token):
            return 9

        def decode(self, tokens, skip_special_tokens):
            assert tokens == [5, 6]
            return '{"formation_energy_per_atom": -1}'

    class LLM:
        def get_input_embeddings(self):
            return lambda ids: torch.ones(len(ids), 4)

        def generate(self, **kwargs):
            assert kwargs["inputs_embeds"].shape == (1, 3, 4)
            return torch.tensor([[5, 6, 9]])

    class Model:
        llm = LLM()

        def encode_cached_atoms(self, atoms):
            return torch.ones(2, 4), (2,)

        def _merge_embeddings(self, text, features, ids, labels, attention):
            assert torch.all(labels[0] == -100)
            return torch.ones(1, 3, 4), None, torch.ones(1, 3), None

    task = {"system": "system", "user": "<atoms>\nProperty name: formation_energy_per_atom."}
    monkeypatch.setitem(sys.modules, "utils", SimpleNamespace(_property_task=lambda _: task))
    adapter = ReleasedCore.__new__(ReleasedCore)
    adapter.device, adapter.tokenizer, adapter.model = torch.device("cpu"), Tokenizer(), Model()
    result = adapter.predict_property("formation_energy_per_atom", torch.ones(2, 256), 10)
    assert result["output"] == '{"formation_energy_per_atom": -1}'
    assert result["stop_token"] == 9 and result["token_limit_reached"] is False


def test_released_edit_tokenizer_preserves_upstream_list_contract():
    from applications.omnimodal.released_alm import _LegacyChatTokenizer

    class Tokenizer:
        eos_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            assert messages == ["prompt"]
            return [1, 2] if kwargs.get("return_dict") is False else {"input_ids": [1, 2]}

    tokenizer = _LegacyChatTokenizer(Tokenizer())
    assert tokenizer.eos_token_id == 9
    assert tokenizer.apply_chat_template(["prompt"], tokenize=True) == [1, 2]
    assert tokenizer.apply_chat_template(["prompt"], return_dict=True) == {"input_ids": [1, 2]}


@pytest.mark.parametrize("released", [False, True])
def test_cli_checks_manifest_counts_and_writes_complete_results(tmp_path, tokenizer, monkeypatch, released):
    train, _ = _shard(tmp_path, "train", [1.0, 3.0])
    validation, cache = _shard(tmp_path, "validation", [2.0, 4.0])
    source_root = tmp_path / "source"
    cache_root = tmp_path / "cache"
    for split in ("train", "validation"):
        (source_root / split).mkdir(parents=True)
    (cache_root / "validation").mkdir(parents=True)
    train.rename(source_root / "train" / "shard-000000.tar")
    validation.rename(source_root / "validation" / "shard-000000.tar")
    cache.rename(cache_root / "validation" / "shard-000000")
    manifest = {
        "format": "alm-source-records-v1", "complete": True,
        "splits": {
            split: {"sources": {f"LLM4Mat-Bench/data/cantor_hea/{split}.csv": 2}}
            for split in ("train", "validation")
        },
    }
    (source_root / "manifest.json").write_text(json.dumps(manifest))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"fixture")
    config = tmp_path / "config.yaml"
    config.write_text("fixture")
    output = tmp_path / "results.json"
    monkeypatch.setattr(
        evaluator, "load_model",
        lambda checkpoint, config_path, device, route: (
            Model(tokenizer), SimpleNamespace(data=SimpleNamespace(orb_checkpoint_sha256=CHECKPOINT))
        ),
    )
    model_args = ["--config", str(config)]
    if released:
        import applications.omnimodal.released_alm as released_alm

        class Released:
            def __init__(self, checkpoint, device):
                self.tokenizer = tokenizer
                self.model = SimpleNamespace(llm=SimpleNamespace(config=SimpleNamespace(_commit_hash="revision")))

            def predict_property(self, property_name, crystal, max_new_tokens):
                return {"output": '{"Ef_per_atom": 2.5}', "generated_tokens": 5,
                        "stop_token": 1, "token_limit_reached": False}

        (checkpoint / "lora_adapter").mkdir()
        (checkpoint / "lora_adapter" / "adapter_model.safetensors").write_bytes(b"fixture")
        (checkpoint / "projector_and_state.pt").write_bytes(b"fixture")
        monkeypatch.setattr(released_alm, "ReleasedCore", Released)
        model_args = ["--model-format", "released-alm", "--orb-checkpoint-sha256", CHECKPOINT, "--device", "xpu"]
    monkeypatch.setattr(sys, "argv", [
        "eval_alm_property", "--checkpoint", str(checkpoint), *model_args,
        "--source-root", str(source_root), "--cache-root", str(cache_root),
        "--dataset", "cantor_hea", "--property", "Ef_per_atom", "--unit", "unverified",
        "--max-new-tokens", "30", "--output", str(output),
    ])
    evaluator.main()
    result = json.loads(output.read_text())
    assert result["complete"] is True and result["expected_heldout_records"] == 2
    assert result["metrics"]["eligible_targets"] == 2
    assert result["train"]["mean"] == 2.0
    assert result["unit_independently_verified"] is False
    assert result["leakage_audit_complete"] is False
    assert result["autocast_dtype"] is None
