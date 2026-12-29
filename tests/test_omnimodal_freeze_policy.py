"""Unit tests for omnimodal freeze-policy resolution and frozen-LLM negative control."""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from src.config import ModelConfig
from src.decoders import RegressionDecoder, TimeSeriesDecoder
from src.model import UnifiedTransformer
from src.training.freeze_policy import (
    clear_placeholder_optimizer_state,
    isolate_token_embedding_optimizer_groups,
    resolve_omnimodal_freeze_policy,
    summarize_freeze_policy,
)

pytestmark = pytest.mark.unit


class _StubBackboneWithLoRA(nn.Module):
    def __init__(self, vocab_size: int = 16, hidden_size: int = 8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.lora_a = nn.Linear(hidden_size, 2, bias=False)
        self.lora_b = nn.Linear(2, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.config = MagicMock(hidden_size=hidden_size)
        self.dtype = torch.float32

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, inputs_embeds, attention_mask=None, **_kwargs):
        h = self.q_proj(inputs_embeds) + self.lora_b(self.lora_a(inputs_embeds))
        out = MagicMock()
        out.logits = self.lm_head(h)
        out.hidden_states = (h,)
        return out


class _StubCrystalDecoder(nn.Module):
    """Simulates a pretrained CSP backbone + trainable Edit bridge."""

    def __init__(self):
        super().__init__()
        self.csp_backbone = nn.Linear(8, 8)
        self.bridge = nn.Linear(8, 8)

    def configure_training(self, *, train_diffusion: bool):
        for p in self.csp_backbone.parameters():
            p.requires_grad = train_diffusion
        for p in self.bridge.parameters():
            p.requires_grad = True


def _build_model(trainable_token_ids=None):
    backbone = _StubBackboneWithLoRA()
    tokenizer = MagicMock()
    tokenizer.__len__ = lambda self=None: 16
    tokenizer.pad_token_id = 0
    tokenizer.get_vocab = lambda: {"<crystal_start>": 14, "<|im_end|>": 15}
    cfg = ModelConfig(
        d_model=8,
        llm_backbone_id="fixture",
        modalities=["text", "crystal"],
        is_interleaved_qa=True,
        modality_start_end_token_indices={"crystal": (14, 15)},
        max_crystal_atoms=4,
        trainable_token_ids=trainable_token_ids,
    )
    with (
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=backbone),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
    ):
        model = UnifiedTransformer(cfg)
    model.decoders["time_series"] = TimeSeriesDecoder(d_model=8, horizon=4, num_vars=1)
    model.decoders["dna_expression"] = RegressionDecoder(8, 1, pool="last")
    model.decoders["crystal"] = _StubCrystalDecoder()
    return model


def test_maximal_frozen_and_lora_regimes_enforce_disjoint_groups(offline_hf):
    model = _build_model(trainable_token_ids=["<crystal_start>", "<|im_end|>"])

    groups_frozen = resolve_omnimodal_freeze_policy(model, regime="maximal_frozen")
    assert groups_frozen["lora"] == []
    assert len(groups_frozen["projectors"]) > 0
    assert len(groups_frozen["new_token_embeddings"]) == 2
    assert not any(p.requires_grad for p in model.backbone.q_proj.parameters())
    assert not any(p.requires_grad for p in model.backbone.lora_a.parameters())
    assert not any(p.requires_grad for p in model.decoders["crystal"].csp_backbone.parameters())
    assert all(p.requires_grad for p in model.decoders["crystal"].bridge.parameters())
    assert all(p.requires_grad for p in model.decoders["dna_expression"].parameters())

    groups_lora = resolve_omnimodal_freeze_policy(model, regime="lora", apply_lora=False)
    assert len(groups_lora["lora"]) == 2
    assert len(groups_lora["new_token_embeddings"]) == 2
    assert not any(p.requires_grad for p in model.backbone.q_proj.parameters())

    summary = summarize_freeze_policy(model, groups_lora)
    assert summary["total_trainable"] == sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    # Re-asserting after resume is idempotent.
    groups_again = resolve_omnimodal_freeze_policy(model, regime="lora", apply_lora=False)
    assert [len(v) for v in groups_again.values()] == [len(v) for v in groups_lora.values()]


def test_frozen_llm_negative_control_preserves_text_logits(offline_hf):
    model = _build_model(trainable_token_ids=None)
    groups = resolve_omnimodal_freeze_policy(model, regime="maximal_frozen")
    opt = torch.optim.AdamW(groups["projectors"], lr=0.1)

    text_only = {"text": torch.tensor([[1, 2, 3, 4]]), "text_labels": torch.tensor([[-100, -100, 3, 4]])}
    with torch.no_grad():
        logits_before, _ = model(text_only)

    # Train projector on a crystal-spliced batch.
    crystal_batch = {
        "text": torch.tensor([[1, 14, 15, 3, 4]]),
        "text_labels": torch.tensor([[-100, -100, -100, 3, 4]]),
        "crystal": [torch.randn(2, 256)],
    }
    _, loss = model(crystal_batch)
    loss.backward()
    opt.step()

    with torch.no_grad():
        logits_after, _ = model(text_only)
    assert torch.equal(logits_before, logits_after)


def test_resume_clears_momentum_for_newly_frozen_placeholder_rows(offline_hf):
    model = _build_model(trainable_token_ids=[13])
    model.config.mask_modality_output_logits = True
    params = model.configure_trainable_token_embeddings()
    opt = torch.optim.AdamW(
        [{"params": params, "name": "new_token_embeddings", "weight_decay": 0.0}], lr=0.1
    )
    for param in params:
        param.grad = torch.ones_like(param)
    opt.step()
    opt.zero_grad()
    before = [param.detach().clone() for param in params]
    clear_placeholder_optimizer_state(model, opt)
    sum(param[13].sum() for param in params).backward()
    opt.step()
    for param, old in zip(params, before):
        assert torch.equal(param[14:16], old[14:16])
        assert not torch.equal(param[13], old[13])

    with pytest.raises(ValueError, match="cannot be trainable"):
        model.configure_trainable_token_embeddings([14])


def test_native_optimizer_isolates_row_masked_embeddings_from_weight_decay(offline_hf):
    model = _build_model(trainable_token_ids=[13])
    model.config.mask_modality_output_logits = True
    params = model.configure_trainable_token_embeddings()
    opt = torch.optim.AdamW(
        [{"params": params, "name": "other"}], lr=0.1, weight_decay=0.2
    )
    isolate_token_embedding_optimizer_groups(model, opt)
    embedding_group = next(g for g in opt.param_groups if g["name"] == "new_token_embeddings")
    assert embedding_group["weight_decay"] == 0
    before = [param.detach().clone() for param in params]
    sum(param[13].sum() for param in params).backward()
    opt.step()
    for param, old in zip(params, before):
        assert torch.equal(param[14:16], old[14:16])
        assert not torch.equal(param[13], old[13])
