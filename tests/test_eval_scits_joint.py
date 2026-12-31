"""Joint-run SciTS evaluation uses the training adapter without target leakage."""

import io
import json
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("webdataset")

from applications.timeseries.eval_scits_joint import _prepare_sample, _sample_identities, evaluate
from src.data.multi_webdataset import ModalityAwareWebDatasetWrapper, MultiWebDataset
from src.data.omnimodal_builder import _InterleavedSciTSDataset


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, return_tensors="pt", padding=False, truncation=False, max_length=None):
        ids = [ord(c) + 2 for c in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return SimpleNamespace(input_ids=torch.tensor([ids]))

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(value - 2) for value in ids if value > 1)


class _Model:
    def __init__(self):
        self.encoders = {"time_series": SimpleNamespace(tokens_per_instance=lambda: 3)}
        self.batches = []

    def eval(self):
        return self

    def generate(self, batch, **kwargs):
        self.batches.append(batch)
        return torch.tensor([[ord(c) + 2 for c in "Option B is correct."] + [1]])


def _config(max_length=256):
    return SimpleNamespace(
        is_interleaved_qa=True, ts_projector="linear",
        max_merged_seq_length=max_length,
        modality_start_end_token_indices={"time_series": (500, 501)},
    )


def _raw(caption="Question: Choose a letter.\nAnswer: Option B is correct.", sample_id="1"):
    data = io.BytesIO()
    np.save(data, np.array([[1.0], [2.0], [3.0]], dtype=np.float32))
    metadata = {
        "id": sample_id, "task_id": "MEU04", "task_type": "mcq",
        "gt_result": {"answer": "B"}, "gt_text": "Option B is correct.",
    }
    return {"__key__": sample_id, "ts.npy": data.getvalue(), "text": caption.encode(),
            "meta.json": json.dumps(metadata).encode()}


def _shard(path, rows):
    with tarfile.open(path, "w") as archive:
        for raw in rows:
            for key in ("meta.json", "text", "ts.npy"):
                payload = raw[key]
                member = tarfile.TarInfo(f"{raw['__key__']}.{key}")
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))


def test_joint_prompt_matches_training_adapter_and_contains_no_answer():
    raw = _raw()
    config = _config()
    tok = _Tokenizer()
    transform = ModalityAwareWebDatasetWrapper.sample_transform(tok, "time_series", config, max_length=254)
    _, prompt = _prepare_sample(raw, transform, config, 3)
    processed = MultiWebDataset._process_time_series_sample(
        None, (raw["ts.npy"], raw["text"], raw["meta.json"], None, None))
    training = transform.transform_sample(processed)
    prompt_length = training["_prompt_len"]
    adapted = list(_InterleavedSciTSDataset([training], (500, 501), text_budget=253))[0]
    assert torch.equal(prompt["text"], adapted["text"][:prompt_length + 2])
    assert torch.equal(prompt["time_series"], adapted["time_series"])
    assert torch.all(prompt["text_labels"] == -100)
    assert tok.decode(prompt["text"][2:].tolist()) == "Question: Choose a letter.\nAnswer:"


def test_joint_mcq_prompt_includes_instruction_but_not_target():
    from applications.timeseries.convert_scits_to_webdataset import MCQ_INSTRUCTION, _compose_text

    caption = _compose_text({
        "task_id": ["MEU04"], "input_text": "Choose a letter.",
        "gt_text": "Option B is correct.", "gt_result": {"answer": "B"},
    })
    config = _config()
    tok = _Tokenizer()
    transform = ModalityAwareWebDatasetWrapper.sample_transform(tok, "time_series", config, max_length=254)
    _, prompt = _prepare_sample(_raw(caption), transform, config, 3)
    assert tok.decode(prompt["text"][2:].tolist()) == (
        f"Question: Choose a letter.\n{MCQ_INSTRUCTION}\nAnswer:"
    )


def test_evaluate_reads_shards_generates_continuation_and_scores(tmp_path):
    shard = tmp_path / "val.tar"
    _shard(shard, [_raw(), _raw(sample_id="2")])
    model = _Model()
    result = evaluate(model, _Tokenizer(), _config(), [shard], device="cpu", max_new_tokens=64)
    assert result["selection"]["seen"] == 2
    dataset = result["datasets"]["MEU04"]
    assert dataset["metrics"]["accuracy_all"] == 1
    assert dataset["records"][0]["prediction"] == "Option B is correct."
    assert dataset["records"][0]["prompt"] == "Question: Choose a letter.\nAnswer:"
    assert not dataset["records"][0]["hit_generation_limit"]
    assert model.batches[0]["text"].shape[0] == 1
    assert model.batches[0]["text"][0, :2].tolist() == [500, 501]


def test_dataset_sampling_is_reproducible_and_independent_of_gold(tmp_path):
    rows = [_raw(sample_id=str(index)) for index in range(6)]
    for raw in rows[3:]:
        metadata = json.loads(raw["meta.json"])
        metadata["task_id"] = "OTHER"
        raw["meta.json"] = json.dumps(metadata).encode()
    shard = tmp_path / "val.tar"
    _shard(shard, rows)
    selected, counts = _sample_identities([shard], 2, 12)
    assert counts == {"MEU04": {"available": 3, "selected": 2},
                      "OTHER": {"available": 3, "selected": 2}}
    for raw in rows:
        metadata = json.loads(raw["meta.json"])
        metadata["gt_result"] = {"answer": "A"}
        raw["meta.json"] = json.dumps(metadata).encode()
    _shard(shard, list(reversed(rows)))
    assert _sample_identities([shard], 2, 12)[0] == selected
    result = evaluate(_Model(), _Tokenizer(), _config(), [shard], device="cpu",
                      max_new_tokens=64, sample_per_dataset=2, sample_seed=12)
    assert result["selection"]["seen"] == 4
    assert result["selection"]["sampling"]["datasets"] == counts
    with pytest.raises(ValueError, match="cannot be combined"):
        evaluate(_Model(), _Tokenizer(), _config(), [shard], device="cpu",
                 max_new_tokens=64, limit=1, sample_per_dataset=1)


def test_training_length_exclusions_are_counted(tmp_path):
    shard = tmp_path / "val.tar"
    _shard(shard, [_raw(), _raw("Question: " + "x" * 100 + "\nAnswer: B", "2")])
    result = evaluate(_Model(), _Tokenizer(), _config(100), [shard], device="cpu", max_new_tokens=32)
    assert result["selection"]["seen"] == 2
    assert result["selection"]["evaluated"] == 1
    assert result["selection"]["excluded"] == [{"id": "2", "task_id": "MEU04", "reason": "training_text_budget"}]


def test_missing_metadata_fails_loudly():
    raw = _raw()
    del raw["meta.json"]
    transform = ModalityAwareWebDatasetWrapper.sample_transform(_Tokenizer(), "time_series", _config(), 254)
    with pytest.raises(ValueError, match="Incomplete SciTS sample"):
        _prepare_sample(raw, transform, _config(), 3)


def test_marker_in_target_cannot_suppress_required_prompt_marker():
    raw = _raw("Question: Choose a letter.\nAnswer: " + chr(498))
    transform = ModalityAwareWebDatasetWrapper.sample_transform(_Tokenizer(), "time_series", _config(), 254)
    with pytest.raises(ValueError, match="exactly one adjacent"):
        _prepare_sample(raw, transform, _config(), 3)


def test_joint_generation_uses_real_hf_continuation(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3ForCausalLM"):
        pytest.skip("Qwen3 requires a recent Transformers release")
    from src.config import ModelConfig
    from src.encoders.time_series import TimeSeriesEncoder
    from src.model import UnifiedTransformer
    from torch import nn

    torch.manual_seed(8)
    hf_config = transformers.Qwen3Config(
        vocab_size=512, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=256, pad_token_id=0, eos_token_id=1,
    )
    hf_config._attn_implementation = "eager"
    model = UnifiedTransformer.__new__(UnifiedTransformer)
    nn.Module.__init__(model)
    model.config = ModelConfig(
        modalities=["text", "time_series"], is_interleaved_qa=True,
        modality_start_end_token_indices={"time_series": (500, 501)},
        ts_projector="linear", max_merged_seq_length=256,
    )
    model.backbone = transformers.Qwen3ForCausalLM(hf_config)
    model.encoders = nn.ModuleDict({
        "time_series": TimeSeriesEncoder(encoder_type="linear", num_vars=1, d_ts=4, max_ts_length=3)
    })
    model.projectors = nn.ModuleDict({"time_series": nn.Linear(4, 16)})
    model.tokenizer = _Tokenizer()
    actual_outputs = []
    generate = model.backbone.generate

    def capture(*args, **kwargs):
        output = generate(*args, **kwargs)
        actual_outputs.append(output)
        return output

    monkeypatch.setattr(model.backbone, "generate", capture)
    prefill = []

    def capture_prefill(module, args, kwargs):
        if kwargs.get("inputs_embeds") is not None:
            prefill.append(kwargs["inputs_embeds"].detach().clone())

    handle = model.backbone.register_forward_pre_hook(capture_prefill, with_kwargs=True)
    shard = tmp_path / "val.tar"
    _shard(shard, [_raw()])
    try:
        result = evaluate(model, model.tokenizer, model.config, [shard], device="cpu", max_new_tokens=4)
    finally:
        handle.remove()
    record = result["datasets"]["MEU04"]["records"][0]
    assert record["prediction"] == model.tokenizer.decode(actual_outputs[0][0].tolist())
    assert record["generated_tokens"] == actual_outputs[0].shape[1]
    assert not record["prediction"].startswith("Question:")
    with torch.no_grad():
        features = model.projectors["time_series"](
            model.encoders["time_series"](torch.tensor([[[1.0], [2.0], [3.0]]]))
        )
    torch.testing.assert_close(prefill[0][:, :3], features)


def test_checkpoint_validation_fails_closed(tmp_path):
    from applications.timeseries.eval_scits_joint import _load_checkpoint
    from omegaconf import OmegaConf
    from safetensors.torch import save_file

    model = torch.nn.Linear(2, 1)
    config = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create({"training": {"lora_enabled": False}}), config)
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    assert _load_checkpoint(model, tmp_path, config) == 0
    (tmp_path / "training_state.json").write_text(json.dumps({"step": "final"}))
    assert _load_checkpoint(model, tmp_path, config) == "final"
    save_file({"weight": model.weight.detach()}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Checkpoint/model mismatch"):
        _load_checkpoint(model, tmp_path, config)
    save_file({"weight": torch.zeros(2, 2), "bias": torch.zeros(2)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="tensor shapes differ"):
        _load_checkpoint(model, tmp_path, config)
    OmegaConf.save(OmegaConf.create({"training": {"lora_enabled": True}}), config)
    with pytest.raises(ValueError, match="LoRA"):
        _load_checkpoint(model, tmp_path, config)


def test_joint_checkpoint_restores_lora_and_checks_metadata(tmp_path):
    from applications.timeseries.eval_scits_joint import _load_checkpoint
    from omegaconf import OmegaConf
    from safetensors.torch import save_file
    from src.utils.lora_utils import apply_lora_torchtune

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Sequential(torch.nn.Linear(3, 2))

    config = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create({"training": {
        "lora_enabled": True, "lora_r": 2, "lora_alpha": 4,
        "lora_dropout": 0.0, "lora_target_modules": None,
    }}), config)
    original = Model()
    original.backbone = apply_lora_torchtune(original.backbone, rank=2, alpha=4, dropout=0.0)
    with torch.no_grad():
        original.backbone[0].lora_b.weight.fill_(0.25)
    original.eval()
    save_file(original.state_dict(), tmp_path / "model.safetensors")
    meta = tmp_path / "lora_adapter.pt.meta.json"
    meta.write_text(json.dumps({"rank": 2, "alpha": 4, "target_modules": None}))
    restored = Model()
    _load_checkpoint(restored, tmp_path, config)
    restored.eval()
    inputs = torch.tensor([[1., 2., 3.]])
    torch.testing.assert_close(restored.backbone(inputs), original.backbone(inputs))
    meta.write_text(json.dumps({"rank": 2, "alpha": 8, "target_modules": None}))
    with pytest.raises(ValueError, match="metadata"):
        _load_checkpoint(Model(), tmp_path, config)


def test_main_preserves_legacy_final_checkpoint_tag(tmp_path, monkeypatch):
    import sys

    from applications.timeseries import eval_scits_joint

    checkpoint = tmp_path / "step_final"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    config = tmp_path / "config.yaml"
    config.write_text("config")
    shards = tmp_path / "shards"
    shards.mkdir()
    (shards / "val.tar").write_bytes(b"data")
    output = tmp_path / "output.json"
    tokenizer = _Tokenizer()
    tokenizer.is_fast = True
    tokenizer.name_or_path = "test"
    tokenizer.backend_tokenizer = SimpleNamespace(to_str=lambda: "tokenizer")
    model = SimpleNamespace(to=lambda device: None)
    monkeypatch.setattr(eval_scits_joint, "build_model", lambda config: (model, tokenizer, object()))
    monkeypatch.setattr(eval_scits_joint, "_load_checkpoint", lambda *args: "final")
    monkeypatch.setattr(eval_scits_joint, "evaluate", lambda *args, **kwargs: {"datasets": {}})
    monkeypatch.setattr(sys, "argv", [
        "eval_scits_joint.py", "--checkpoint", str(checkpoint), "--config", str(config),
        "--val-shards", str(shards), "--output", str(output), "--device", "cpu",
    ])
    eval_scits_joint.main()
    assert json.loads(output.read_text())["provenance"]["checkpoint_step"] == "final"


def test_joint_checkpoint_loads_lazy_crystal_backend(tmp_path):
    from applications.timeseries.eval_scits_joint import _load_checkpoint
    from omegaconf import OmegaConf
    from safetensors.torch import save_file
    from torch import nn

    class Backend(nn.Module):
        def __init__(self):
            super().__init__()
            self._diffusion_module = None

        def ensure_loaded(self):
            self._diffusion_module = nn.Linear(2, 2)

    class Crystal(nn.Module):
        def __init__(self):
            super().__init__()
            self.backend = Backend()

    class JointModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoders = nn.ModuleDict({"crystal": Crystal()})

    saved = JointModel()
    saved.decoders["crystal"].backend.ensure_loaded()
    save_file(saved.state_dict(), tmp_path / "model.safetensors")
    config = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create({"training": {"lora_enabled": False}}), config)
    restored = JointModel()
    _load_checkpoint(restored, tmp_path, config)
    torch.testing.assert_close(
        restored.decoders["crystal"].backend._diffusion_module.weight,
        saved.decoders["crystal"].backend._diffusion_module.weight,
    )
