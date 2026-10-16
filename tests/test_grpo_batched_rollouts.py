"""ZoneDTrainer generates a prompt's G completions in one call and scores them in one forward.

The batched log-probs must equal scoring each completion alone, and the sampled
token ids (cut after eos, first token kept) are what the loss scores. Skipped
where torchtune is not installed (trainer_grpo imports its GRPO loss; CI does
not install it).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

pytest.importorskip("torchtune")
from src.training.trainer_grpo import ZoneDTrainer, _trim_after_eos

pytestmark = pytest.mark.unit

PAD, EOS = 0, 2


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ([5, 6, EOS, PAD, PAD], [5, 6, EOS]),  # finished early: padded after eos
        ([5, 6, 7], [5, 6, 7]),  # hit max_new_tokens, no eos
        ([EOS, PAD], [EOS]),
    ],
)
def test_trim_after_eos(row, expected):
    assert _trim_after_eos(torch.tensor(row), EOS).tolist() == expected


class _FakeTokenizer:
    pad_token_id = PAD
    eos_token_id = EOS

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(
            str(i) for i in ids.tolist() if not (skip_special_tokens and i in (PAD, EOS))
        )


class _FakeGenerator(nn.Module):
    """Returns a fixed batched generate output, as HF does from inputs_embeds: new tokens only."""

    def __init__(self, output):
        super().__init__()
        self.output = output
        self.kwargs = None

    def generate(self, prompt_batch, **kwargs):
        self.kwargs = kwargs
        return self.output


def _trainer(model, num_generations):
    trainer = ZoneDTrainer.__new__(ZoneDTrainer)
    trainer.model = model
    trainer.tokenizer = _FakeTokenizer()
    trainer.num_generations = num_generations
    trainer.max_completion_length = 5
    trainer.temperature, trainer.top_k, trainer.top_p = 1.0, 20, 0.95
    return trainer


def test_generate_completions_is_one_call_and_keeps_first_token():
    output = torch.tensor([[5, 6, EOS, PAD, PAD], [7, 8, 9, 10, 11], [EOS, PAD, PAD, PAD, PAD]])
    model = _FakeGenerator(output)
    texts, ids = _trainer(model, num_generations=3)._generate_completions({"text": None})
    assert model.kwargs["num_return_sequences"] == 3
    assert [row.tolist() for row in ids] == [[5, 6, EOS], [7, 8, 9, 10, 11], [EOS]]
    assert texts == ["5 6", "7 8 9 10 11", ""]


class _FakeInterleaved(nn.Module):
    """Stands in for UnifiedTransformer's interleaved forward: drops pad tokens,
    puts DNA_LEN modality embeddings in front of each row's text, right-pads
    the merged rows, and runs a causal model over them."""

    DNA_LEN = 3

    def __init__(self, vocab=16, dim=8):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(vocab, dim)
        self.dna = nn.Parameter(torch.randn(self.DNA_LEN, dim))
        self.rnn = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Linear(dim, vocab)

    def forward(self, batch):
        rows = [torch.cat([self.dna, self.emb(ids[ids != PAD])]) for ids in batch["text"]]
        hidden, _ = self.rnn(pad_sequence(rows, batch_first=True))
        return self.head(hidden), None


def test_batched_log_probs_match_one_completion_at_a_time():
    model = _FakeInterleaved()
    trainer = _trainer(model, num_generations=3)
    prompt = torch.tensor([[4, 5, 6, 7]])
    completions = [torch.tensor(c) for c in ([8, 9, EOS], [10, 11, 12, 13, EOS], [EOS])]

    padded = pad_sequence(completions, batch_first=True, padding_value=PAD)
    batch = {"text": torch.cat([prompt.expand(3, -1), padded], dim=1)}
    batched = trainer._get_log_probs(model, batch, prompt_len=4)
    assert batched.shape == (3, 5)

    for row, comp in enumerate(completions):
        alone = trainer._get_log_probs(model, {"text": torch.cat([prompt, comp[None]], dim=1)}, 4)
        torch.testing.assert_close(batched[row, : len(comp)], alone[0], rtol=0, atol=1e-6)
