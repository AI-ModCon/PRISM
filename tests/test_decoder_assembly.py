"""Phase 1 tests: output-decoder config + model assembly.

Locks the output-decoder assembly contract:
- config default is ["text"]; checkpoints without the key behave as today,
- is_vla -> ["text","action"] back-compat shim,
- self.decoders ModuleDict is built from config (and only those),
- the canonical model YAML surfaces output_decoders to Hydra.

Config/YAML tests are pure unit. The model-assembly tests construct a tiny
backbone-less UnifiedTransformer (no network).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from src.config import ModelConfig

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------
# Config: defaults + back-compat
# --------------------------------------------------------------------------


def test_output_decoders_default_is_text_only():
    cfg = ModelConfig(modalities=["text"])
    assert cfg.output_decoders == ["text"]
    assert cfg.decoder_configs == {}


def test_legacy_config_without_field_behaves_as_text_only():
    # Simulates an old checkpoint/config that never knew about output_decoders:
    # the dataclass default must reproduce the pre-Phase-1 behavior.
    cfg = ModelConfig(modalities=["text", "image"])
    assert cfg.output_decoders == ["text"]


def test_is_vla_maps_to_text_action():
    cfg = ModelConfig(modalities=["text", "image"], is_vla=True)
    assert cfg.output_decoders == ["text", "action"]


def test_is_vla_mapping_is_idempotent():
    cfg = ModelConfig(
        modalities=["text", "image"], is_vla=True, output_decoders=["text", "action"]
    )
    assert cfg.output_decoders == ["text", "action"]


def test_explicit_output_decoders_preserved_when_not_vla():
    cfg = ModelConfig(modalities=["text"], output_decoders=["text"])
    assert cfg.output_decoders == ["text"]


def test_output_decoders_coerced_to_str():
    # OmegaConf can hand us non-str scalars; __post_init__ normalizes.
    cfg = ModelConfig(modalities=["text"], output_decoders=["text"])
    assert all(isinstance(d, str) for d in cfg.output_decoders)


# --------------------------------------------------------------------------
# Model assembly (tiny, backbone-less)
# --------------------------------------------------------------------------


# ModelConfig's defaults describe prism-nano (d_model=1280, 20 layers, 8
# experts), which assembles to 3.73B parameters and ~19.5 GB of RSS -- more
# than a hosted CI runner has, and it is never freed between tests. These
# tests only assert on *structure* (which decoders exist, that the text
# decoder is param-less, that no action head is built), never on dimensions,
# so shrink every size knob. The assembly path under test is identical; only
# the tensors are small.
_TINY_DIMS = dict(
    d_model=64,
    d_text=64,
    num_layers=2,
    num_heads=2,
    num_experts=2,
    vocab_size=512,
)


def _tiny_text_model():
    from src.model import UnifiedTransformer

    cfg = ModelConfig(
        modalities=["text"],
        llm_backbone_id=None,
        output_decoders=["text"],
        **_TINY_DIMS,
    )
    return UnifiedTransformer(cfg)


def test_decoders_moduledict_built_from_config(offline_hf):
    from src.decoders import LMHeadDecoder

    m = _tiny_text_model()
    assert "text" in m.decoders
    assert isinstance(m.decoders["text"], LMHeadDecoder)
    # text_decoder handle points at the same instance.
    assert m.text_decoder is m.decoders["text"]


def test_text_decoder_adds_no_parameters(offline_hf):
    # The text decoder is param-less on every path, so it must not change the
    # trainable surface (keeps checkpoints/keys stable).
    m = _tiny_text_model()
    assert sum(p.numel() for p in m.decoders.parameters()) == 0


def test_backbone_less_text_loss_masks_placeholder_logits(offline_hf):
    import torch

    model = _tiny_text_model()
    model.config.mask_modality_output_logits = True
    model.config.modality_start_end_token_indices = {"time_series": (30, 31)}
    ids = torch.tensor([[2, 3, 4, 5]])
    logits, loss = model({"text": ids}, labels=ids)
    assert torch.isneginf(logits[..., [30, 31]]).all()
    assert torch.isfinite(loss)
    loss.backward()


def test_non_vla_model_has_no_action_head(offline_hf):
    m = _tiny_text_model()
    assert not hasattr(m, "action_head")


def test_dna_expression_decoder_registers_without_vla_collision(offline_hf):
    from src.decoders import RegressionDecoder
    from src.model import UnifiedTransformer

    cfg = ModelConfig(
        modalities=["text"],
        llm_backbone_id=None,
        output_decoders=["text", "dna_expression"],
        decoder_configs={"dna_expression": {"pool": "last", "target_mean": 1.5, "target_std": 0.5}},
        **_TINY_DIMS,
    )
    m = UnifiedTransformer(cfg)
    assert "dna_expression" in m.decoders
    assert not hasattr(m, "action_head")
    dec = m.decoders["dna_expression"]
    assert isinstance(dec, RegressionDecoder)
    assert (dec.output_dim, dec.pool, dec.target_mean, dec.target_std) == (1, "last", 1.5, 0.5)


def test_unknown_decoder_name_raises(offline_hf):
    from src.model import UnifiedTransformer

    cfg = ModelConfig(
        modalities=["text"],
        llm_backbone_id=None,
        output_decoders=["text", "bogus"],
        **_TINY_DIMS,
    )
    with pytest.raises(ValueError, match="Unknown output decoder"):
        UnifiedTransformer(cfg)


# --------------------------------------------------------------------------
# Hydra YAML surface
# --------------------------------------------------------------------------


def test_canonical_model_yaml_surfaces_output_decoders():
    cfg = yaml.safe_load(
        Path("src/conf/model/prism_olmo3_7b.yaml").read_text()
    )
    assert cfg["output_decoders"] == ["text"]


def test_omnimodal_1b_preset_contract():
    cfg = yaml.safe_load(
        Path("src/conf/model/prism_olmo_1b_omnimodal.yaml").read_text()
    )
    assert cfg["backbone_id"] == "allenai/OLMo-1B-0724-hf"
    assert cfg["backbone_revision"] == "d7cbab742d80589e714b1a2d7f838dcd21cbe143"
    assert cfg["tokenizer_id"] == "tokenizers/prism-olmo-1b-omnimodal"
    assert cfg["modalities"] == ["text", "dna", "time_series", "crystal"]
    assert cfg["output_decoders"] == ["text", "time_series", "dna_expression", "crystal"]
    assert cfg["d_dna"] == 2560
    assert cfg["dna_model_name"] == "InstaDeepAI/nucleotide-transformer-2.5b-multi-species"
    assert cfg["projector_norm_mode"] == "l2_token"
    assert cfg["projector_target_norm"] == 0.25
    assert cfg["projector_modality_embed_scale"] == 0.0055
    assert cfg["projector_overrides"]["crystal"]["norm_mode"] == "l2_token"
    assert cfg["projector_overrides"]["crystal"]["target_norm"] == 0.25
    assert cfg["projector_overrides"]["crystal"]["modality_embed_scale"] == 0.0055
    assert cfg["ts_projector"] == "intern_s2_397b"
    assert cfg["d_ts"] == 4096
    assert cfg["ts_variates"] == 10
    assert cfg["ts_load_pretrained"] is True
    assert cfg["mask_modality_output_logits"] is True
    assert not set(cfg["trainable_token_ids"]) & {
        "<ts>", "<ts/>", "<crystal_start>", "<crystal_end>",
        "<dna_ref_start>", "<dna_ref_end>", "<dna_var_start>", "<dna_var_end>",
    }
    assert "[atoms_7]" in cfg["trainable_token_ids"]
    assert "<|im_end|>" in cfg["trainable_token_ids"]


def test_omnimodal_placeholder_mask_reaches_model_config():
    from hydra import compose, initialize_config_dir
    from src.train import build_model_config

    conf = Path("src/conf").resolve()
    with initialize_config_dir(version_base=None, config_dir=str(conf)):
        cfg = compose(config_name="config", overrides=["model=prism_olmo_1b_omnimodal"])
    model_config = build_model_config(cfg)
    assert model_config.mask_modality_output_logits
    assert set(model_config.modality_start_end_token_indices) == {
        "time_series", "crystal", "dna_reference", "dna_variant"
    }


def test_frozen_dna_encoder_rejects_random_width_adapter(offline_hf, monkeypatch):
    import torch.nn as nn
    import src.model
    from src.model import UnifiedTransformer

    class _StubDNAEncoder(nn.Module):
        def __init__(self, d_dna, **_kwargs):
            super().__init__()
            self.model_hidden_dim = 2560
            self.hidden_dim = d_dna
            self.proj = nn.Identity() if d_dna == 2560 else nn.Linear(2560, d_dna)

    monkeypatch.setattr(src.model, "DNAEncoder", _StubDNAEncoder)

    bad = ModelConfig(
        modalities=["text", "dna"],
        llm_backbone_id=None,
        freeze_encoders=True,
        d_dna=768,
        **_TINY_DIMS,
    )
    with pytest.raises(ValueError, match="random adapter.*2560 -> 768"):
        UnifiedTransformer(bad)

    good = ModelConfig(
        modalities=["text", "dna"],
        llm_backbone_id=None,
        freeze_encoders=True,
        d_dna=2560,
        **_TINY_DIMS,
    )
    model = UnifiedTransformer(good)
    assert isinstance(model.encoders["dna"].proj, nn.Identity)
