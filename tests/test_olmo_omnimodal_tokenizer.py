"""Offline compatibility checks for the omnimodal OLMo tokenizer."""

import pytest

pytest.importorskip("transformers")
from transformers import AutoTokenizer

from tools.build_olmo_omnimodal_tokenizer import (
    CHATML_TOKENS,
    CRYSTAL_TOKENS,
    DESTINATION,
    SOURCE,
    vocab_fingerprint,
)


def test_omnimodal_tokenizer_preserves_original_vocabulary_and_special_tokens():
    original = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    old_vocab, new_vocab = original.get_vocab(), tokenizer.get_vocab()

    assert all(new_vocab[token] == token_id for token, token_id in old_vocab.items())
    assert len(new_vocab) == len(old_vocab) + len(CRYSTAL_TOKENS) + len(CHATML_TOKENS)
    assert set(original.all_special_tokens).issubset(tokenizer.all_special_tokens)
    for token in CRYSTAL_TOKENS + CHATML_TOKENS:
        assert token in tokenizer.all_special_tokens
        assert tokenizer.encode(token, add_special_tokens=False) == [new_vocab[token]]
    assert [new_vocab[token] for token in CRYSTAL_TOKENS] == list(range(50296, 50306))


def test_chatml_delimiters_do_not_merge_with_response_tokens():
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    text = "<|im_start|>assistant\nThe material is stable.<|im_end|>"
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    boundary = text.index("<|im_end|>")
    end_index = encoded.input_ids.index(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    assert encoded.offset_mapping[end_index] == (boundary, len(text))
    assert all(not (start < boundary < end) for start, end in encoded.offset_mapping)


def test_tokenizer_builder_round_trips(tmp_path, monkeypatch):
    from tools.build_olmo_omnimodal_tokenizer import main

    destination = tmp_path / "tokenizer"
    monkeypatch.setattr("sys.argv", ["build-tokenizer", "--destination", str(destination)])
    main()
    generated = AutoTokenizer.from_pretrained(destination, local_files_only=True)
    committed = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    assert vocab_fingerprint(generated.get_vocab()) == vocab_fingerprint(committed.get_vocab())
    with pytest.raises(FileExistsError):
        main()
