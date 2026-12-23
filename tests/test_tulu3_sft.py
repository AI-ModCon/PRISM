"""Offline tests for Tulu 3 assistant-only SFT formatting and deterministic splits."""

import pytest
import torch

pytest.importorskip("transformers")
from transformers import AutoTokenizer

from src.data.collate import MultimodalCollator
from src.data.tulu3 import assign_tulu3_split, encode_tulu3_sft
from tools.build_olmo_omnimodal_tokenizer import DESTINATION

pytestmark = pytest.mark.unit


def test_tulu3_sft_supervises_only_assistant_turns_and_eos():
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    record = {
        "id": "tulu-001",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4."},
            {"role": "user", "content": "And 3+3?"},
            {"role": "assistant", "content": "6."},
        ],
    }
    sample = encode_tulu3_sft(record, tokenizer, max_length=256)
    assert set(sample) == {"text", "text_labels"}
    assert sample["text"].shape == sample["text_labels"].shape
    # Does not use ChatML delimiters.
    full = tokenizer.decode(sample["text"])
    assert "<|im_start|>" not in full and "<|im_end|>" not in full
    assert "<|user|>" in full and "<|assistant|>" in full
    # Supervised tokens are strictly assistant content + EOS.
    supervised = tokenizer.decode(sample["text_labels"][sample["text_labels"] != -100])
    assert supervised == f"4.{tokenizer.eos_token}6.{tokenizer.eos_token}"

    batch = MultimodalCollator(tokenizer)([sample])
    assert batch["text"].shape[0] == 1 and batch["text_labels"].shape == batch["text"].shape


def test_tulu3_sft_rejects_bad_records_and_overlength():
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    with pytest.raises(ValueError, match="assistant"):
        encode_tulu3_sft({"messages": [{"role": "user", "content": "hi"}]}, tokenizer, max_length=64)
    with pytest.raises(ValueError, match="crystal markers"):
        encode_tulu3_sft(
            {"messages": [{"role": "user", "content": "<crystal_start>"}, {"role": "assistant", "content": "ok"}]},
            tokenizer, max_length=64,
        )
    with pytest.raises(ValueError, match="max_length"):
        encode_tulu3_sft(
            {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]},
            tokenizer, max_length=2,
        )


def test_tulu3_deterministic_split_is_reproducible_and_balanced():
    splits_a = [assign_tulu3_split({"id": f"row-{i}"}, eval_fraction=0.05) for i in range(2000)]
    splits_b = [assign_tulu3_split({"id": f"row-{i}"}, eval_fraction=0.05) for i in range(2000)]
    assert splits_a == splits_b
    eval_rate = splits_a.count("eval") / len(splits_a)
    assert 0.03 < eval_rate < 0.07
