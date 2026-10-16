"""HF generate from inputs_embeds alone returns only the new tokens.

UnifiedTransformer.generate calls backbone.generate(inputs_embeds=...), and the
GRPO trainer and eval_kegg_aurora.py decode its output whole. If a transformers
upgrade ever prepends a BOS seed again, this fails instead of every completion
silently gaining a stray first token.
"""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")

pytestmark = pytest.mark.unit


def test_generate_from_inputs_embeds_returns_new_tokens_only():
    config = transformers.LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).eval()
    embeds = torch.randn(2, 5, 16)
    with torch.no_grad():
        out = model.generate(
            inputs_embeds=embeds,
            attention_mask=torch.ones(2, 5, dtype=torch.long),
            max_new_tokens=4,
            min_new_tokens=4,
            do_sample=True,  # num_return_sequences > 1 needs sampling, as in GRPO
            num_return_sequences=3,
        )
    assert out.shape == (6, 4)
