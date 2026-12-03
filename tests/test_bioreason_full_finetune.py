"""No-LoRA BioReason presets: config flags, fp32-backbone autocast, trained-weight checkpoints."""

import json
import os
from types import SimpleNamespace

import pytest
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

PRESETS = {
    # preset: (freeze_llm, fp32_trainable_weights)
    "bioreason_sft_proj_only": (True, False),
    "bioreason_sft_full": (False, True),
    "bioreason_grpo_proj_only": (True, False),
    "bioreason_grpo_full": (False, True),
}


def _compose(preset: str):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.join(REPO, "src", "conf"), version_base=None):
        return compose(config_name="config", overrides=["model=prism_olmo_1b", f"training={preset}"])


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_preset_has_no_lora_and_trains_projector(preset):
    pytest.importorskip("hydra")
    t = _compose(preset).training
    freeze_llm, fp32 = PRESETS[preset]
    assert t.lora_enabled is False
    assert t.freeze_connector is False  # the projector always trains
    assert t.freeze_vit is True  # the NT encoder never trains
    assert t.freeze_llm is freeze_llm
    assert bool(t.get("fp32_trainable_weights", False)) is fp32


def test_presets_inherit_the_baselines():
    pytest.importorskip("hydra")
    sft, grpo = _compose("bioreason_sft"), _compose("bioreason_grpo")
    for preset in ("bioreason_sft_proj_only", "bioreason_sft_full"):
        t = _compose(preset).training
        assert t.max_steps == sft.training.max_steps
        assert t.warmup_steps == sft.training.warmup_steps
        assert t.use_reasoning_traces is True
    for preset in ("bioreason_grpo_proj_only", "bioreason_grpo_full"):
        t = _compose(preset).training
        assert t.max_steps == grpo.training.max_steps
        assert t.grpo_num_generations == grpo.training.grpo_num_generations
    # baselines keep LoRA
    assert sft.training.lora_enabled is True and grpo.training.lora_enabled is True


def test_full_finetune_learning_rates_differ_by_scope():
    pytest.importorskip("hydra")
    sft = _compose("bioreason_sft_full").training
    grpo = _compose("bioreason_grpo_full").training
    assert sft.lr_llm < sft.lr_connector
    assert grpo.lr_llm < grpo.lr_connector


def test_autocast_backbone_runs_forward_and_generate_in_bf16():
    from src.training.trainer_grpo import _autocast_backbone
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
    )
    model = LlamaForCausalLM(cfg).float().eval()
    assert next(model.parameters()).dtype == torch.float32
    _autocast_backbone(model, "cpu")

    ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        out = model(input_ids=ids)
        assert out.logits.dtype == torch.bfloat16  # matmuls ran under autocast
        embeds = model.get_input_embeddings()(ids)
        gen = model.generate(inputs_embeds=embeds, max_new_tokens=3, do_sample=False)
    assert gen.shape[0] == 1 and gen.shape[1] == 3
    assert next(model.parameters()).dtype == torch.float32  # master weights untouched


def test_zone_d_saves_only_trained_tensors_without_lora(tmp_path):
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file
    from src.training.trainer_grpo import ZoneDTrainer

    model = torch.nn.ModuleDict(
        {"projectors": torch.nn.Linear(2, 2), "backbone": torch.nn.Linear(2, 2), "encoders": torch.nn.Linear(2, 2)}
    )
    model["encoders"].requires_grad_(False)
    model["backbone"].requires_grad_(False)  # config (1): frozen backbone
    trainer = object.__new__(ZoneDTrainer)
    trainer.model = model
    trainer.is_main = True
    trainer.world_size = 1
    trainer.config = SimpleNamespace(output_dir=str(tmp_path), lora_enabled=False, __dict__={})
    trainer.config.__dict__.update(output_dir=str(tmp_path), lora_enabled=False)
    trainer.save_checkpoint("final")

    saved = load_file(str(tmp_path / "step_final" / "model.safetensors"))
    assert set(saved) == {"projectors.weight", "projectors.bias"}
    assert json.load(open(tmp_path / "step_final" / "training_state.json"))["step"] == "final"
    assert not (tmp_path / "step_final" / "lora_adapter.pt").exists()
