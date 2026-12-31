"""When the configured tokenizer is larger than the backbone's embedding matrix
(e.g. PRISM's custom tokenizer that adds <ts>/<image>/... modality tokens),
UnifiedTransformer must call resize_token_embeddings so input ids beyond the
original vocab are valid.
"""
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from src.config import ModelConfig
from src.model import UnifiedTransformer

pytestmark = pytest.mark.unit


class _StubBackbone(nn.Module):
    """Minimal HF-like backbone: an embedding + config.hidden_size."""

    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self._embed = nn.Embedding(vocab_size, hidden_size)
        self.config = MagicMock()
        self.config.hidden_size = hidden_size
        self.resize_calls: list[int] = []

    def get_input_embeddings(self):
        return self._embed

    def resize_token_embeddings(self, new_size: int):
        self.resize_calls.append(new_size)
        self._embed = nn.Embedding(new_size, self._embed.embedding_dim)
        return self._embed

    def parameters(self, recurse: bool = True):
        return self._embed.parameters(recurse=recurse)


def _make_tokenizer(length: int):
    tok = MagicMock()
    tok.__len__ = lambda self=tok: length
    return tok


def _config():
    return ModelConfig(
        d_model=32,
        num_layers=1,
        num_heads=2,
        num_experts=2,
        llm_backbone_id="Qwen/Qwen3-0.6B",
        modalities=["text", "image"],
    )


def test_resize_invoked_when_tokenizer_larger_than_embedding(offline_hf):
    backbone = _StubBackbone(vocab_size=100, hidden_size=32)
    tokenizer = _make_tokenizer(112)

    with (
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=backbone),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
    ):
        model = UnifiedTransformer(_config())

    assert backbone.resize_calls == [112], backbone.resize_calls
    assert model.backbone.get_input_embeddings().weight.shape[0] == 112


def test_resize_skipped_when_sizes_match(offline_hf):
    backbone = _StubBackbone(vocab_size=128, hidden_size=32)
    tokenizer = _make_tokenizer(128)

    with (
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=backbone),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
    ):
        UnifiedTransformer(_config())

    assert backbone.resize_calls == []


def test_resize_never_shrinks_below_native_embedding(offline_hf):
    """Regression for issue #117: a tokenizer SHORTER than the backbone's
    native embedding must NOT shrink the table. OLMo-1B ships a padded 50304-row
    embedding while the custom interleaved tokenizer is len 50292; the old
    `len(embed) != len(tokenizer)` check shrank it to 50292 (and the distributed
    path shrank it all the way to the base tokenizer's 50280), dropping the rows
    that <ts>=50280/<ts/>=50281 index into. On XPU that OOB embedding gather
    corrupts device memory and later faults (`drm_neo.cpp`, write page-fault).
    The resize must be grow-only: never below the current embedding size.
    """
    backbone = _StubBackbone(vocab_size=50304, hidden_size=32)
    tokenizer = _make_tokenizer(50292)  # custom tokenizer, shorter than native

    with (
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=backbone),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
    ):
        model = UnifiedTransformer(_config())

    # No shrink: table stays at least as large as the native embedding so every
    # valid token id (including the modality tokens) remains in bounds.
    assert backbone.resize_calls == [], backbone.resize_calls
    assert model.backbone.get_input_embeddings().weight.shape[0] == 50304


def test_resize_deterministic_across_ranks(offline_hf):
    """Without sync_module_states FSDP would diverge; the resize path seeds
    RNG so every rank produces identical new rows."""
    results = []
    for _ in range(2):
        torch.manual_seed(999)  # different per-rank RNG before resize
        backbone = _StubBackbone(vocab_size=100, hidden_size=8)
        tokenizer = _make_tokenizer(110)
        with (
            patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=backbone),
            patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
        ):
            UnifiedTransformer(_config())
        results.append(backbone.get_input_embeddings().weight.detach().clone())

    torch.testing.assert_close(results[0], results[1])


def test_trainable_token_ids_masks_base_rows_and_survives_lora_refreeze(offline_hf):
    class _UntiedBackbone(_StubBackbone):
        def __init__(self, vocab_size: int, hidden_size: int):
            super().__init__(vocab_size, hidden_size)
            self._lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        def get_output_embeddings(self):
            return self._lm_head

        def resize_token_embeddings(self, new_size: int):
            super().resize_token_embeddings(new_size)
            self._lm_head = nn.Linear(self._embed.embedding_dim, new_size, bias=False)
            return self._embed

        def parameters(self, recurse: bool = True):
            yield from self._embed.parameters(recurse=recurse)
            yield from self._lm_head.parameters(recurse=recurse)

    backbone = _UntiedBackbone(vocab_size=10, hidden_size=4)
    tokenizer = _make_tokenizer(12)
    tokenizer.get_vocab = lambda: {"<base>": 2, "<crystal_start>": 10, "<|im_end|>": 11}
    cfg = _config()
    cfg.trainable_token_ids = ["<crystal_start>", "<|im_end|>"]

    with (
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=backbone),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
    ):
        model = UnifiedTransformer(cfg)

    # Simulate apply_lora_torchtune re-freezing all non-LoRA params, then re-enabling.
    for p in model.backbone.parameters():
        p.requires_grad = False
    params = model.configure_trainable_token_embeddings()
    assert len(params) == 2
    assert len(model._embedding_grad_hook_handles) == 2
    # Idempotent: calling twice must not stack hooks.
    params = model.configure_trainable_token_embeddings()
    assert len(model._embedding_grad_hook_handles) == 2

    in_before = model.backbone.get_input_embeddings().weight.detach().clone()
    out_before = model.backbone.get_output_embeddings().weight.detach().clone()
    opt = torch.optim.AdamW(params, lr=0.1, weight_decay=0.0)

    ids = torch.tensor([[2, 10, 11]])
    logits = model.backbone.get_output_embeddings()(model.backbone.get_input_embeddings()(ids))
    loss = logits.square().mean()
    loss.backward()
    opt.step()

    in_after = model.backbone.get_input_embeddings().weight.detach()
    out_after = model.backbone.get_output_embeddings().weight.detach()
    # Base rows [0..9] are bit-identical; new rows [10, 11] updated.
    assert torch.equal(in_after[:10], in_before[:10])
    assert torch.equal(out_after[:10], out_before[:10])
    assert not torch.equal(in_after[10:], in_before[10:])
    assert not torch.equal(out_after[10:], out_before[10:])


def test_trainable_token_ids_rejects_unknown_or_out_of_range(offline_hf):
    backbone = _StubBackbone(vocab_size=10, hidden_size=4)
    tokenizer = _make_tokenizer(10)
    tokenizer.get_vocab = lambda: {"a": 0}
    with (
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=backbone),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
    ):
        model = UnifiedTransformer(_config())

    with pytest.raises(ValueError, match="Unknown trainable token"):
        model.configure_trainable_token_embeddings(["<missing>"])
    with pytest.raises(ValueError, match="out of range"):
        model.configure_trainable_token_embeddings([10])
