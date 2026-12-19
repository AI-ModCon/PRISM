"""Offline compatibility checks for the omnimodal OLMo tokenizer."""

import pytest
import torch

pytest.importorskip("transformers")
from transformers import AutoTokenizer

from src.data.chatml import encode_chatml
from src.data.alm_tasks import (
    format_alm_arxiv,
    format_alm_camel,
    format_alm_describe,
    format_alm_edit_prompt,
    format_alm_property,
)
from src.data.collate import MultimodalCollator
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


def test_chatml_supervises_only_assistant_content_and_end_tokens():
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    messages = [
        {"role": "system", "content": "Answer carefully."},
        {"role": "user", "content": "What is this? <crystal_start><crystal_end>"},
        {"role": "assistant", "content": "A crystal."},
        {"role": "user", "content": "And its phase?"},
        {"role": "assistant", "content": "A solid."},
    ]
    example = encode_chatml(messages, tokenizer)
    text, labels = example["text"], example["text_labels"]
    expected_text = "".join(
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
    )
    assert tokenizer.decode(text, skip_special_tokens=False) == expected_text
    supervised = tokenizer.decode(labels[labels != -100], skip_special_tokens=False)
    assert supervised == "A crystal.<|im_end|>A solid.<|im_end|>"
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert (labels == end_id).sum() == 2
    assert (labels[text == tokenizer.convert_tokens_to_ids("<crystal_start>")] == -100).all()
    collated = MultimodalCollator(tokenizer)([example, encode_chatml(messages[:3], tokenizer)])
    assert collated["text"].shape == collated["text_labels"].shape
    assert (collated["text_labels"][1, len(encode_chatml(messages[:3], tokenizer)["text"]):] == -100).all()


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "user", "content": "No answer"}],
        [{"role": "assistant", "content": ""}],
        [{"role": "other", "content": "Hello"}],
        [{"role": "assistant", "content": "<|im_end|>"}],
        [{"role": "assistant", "content": None}],
    ],
)
def test_chatml_rejects_invalid_training_conversations(messages):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    with pytest.raises(ValueError):
        encode_chatml(messages, tokenizer)


def test_chatml_requires_special_delimiters():
    tokenizer = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    with pytest.raises(ValueError, match="single special token"):
        encode_chatml([{"role": "assistant", "content": "Answer"}], tokenizer)


def test_alm_describe_formats_answer_and_accounts_for_spliced_atom_cap():
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    features = torch.randn(4, 256)
    sample = format_alm_describe(
        {"description": "A layered crystal."}, features, tokenizer,
        max_crystal_atoms=2, max_merged_length=2048,
    )
    assert tokenizer.decode(sample["text_labels"][sample["text_labels"] != -100]) == (
        "A layered crystal.<|im_end|>"
    )
    assert sample["crystal"] is features
    assert tokenizer.decode(sample["text"]).count("<crystal_start><crystal_end>") == 1
    exact_limit = len(sample["text"]) - 2 + 2
    format_alm_describe(
        {"description": "A layered crystal."}, features, tokenizer,
        max_crystal_atoms=2, max_merged_length=exact_limit,
    )
    with pytest.raises(ValueError, match="merged length"):
        format_alm_describe(
            {"description": "A layered crystal."}, features, tokenizer,
            max_crystal_atoms=2, max_merged_length=exact_limit - 1,
        )


@pytest.mark.parametrize("record,features", [
    ({"description": ""}, torch.ones(1, 256)),
    ({"description": "<crystal_start>"}, torch.ones(1, 256)),
    ({"description": "Valid"}, torch.empty(0, 256)),
    ({"description": "Valid"}, torch.full((1, 256), float("nan"))),
])
def test_alm_describe_rejects_bad_records_or_features(record, features):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    with pytest.raises(ValueError):
        format_alm_describe(record, features, tokenizer, max_crystal_atoms=8, max_merged_length=2048)


def test_alm_describe_requires_actual_crystal_special_tokens(monkeypatch):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    crystal_id = tokenizer.convert_tokens_to_ids("<crystal_start>")
    convert = tokenizer.convert_ids_to_tokens
    monkeypatch.setattr(
        tokenizer, "convert_ids_to_tokens",
        lambda token_id: "<unk>" if token_id == crystal_id else convert(token_id),
    )
    with pytest.raises(ValueError, match="crystal_start"):
        format_alm_describe(
            {"description": "A crystal."}, torch.ones(1, 256), tokenizer,
            max_crystal_atoms=8, max_merged_length=2048,
        )


def test_alm_property_formats_numeric_target_and_masks_prompt():
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    sample = format_alm_property(
        {"Ef_per_atom": "0.0977878227"}, "Ef_per_atom", torch.ones(8, 256), tokenizer,
        max_crystal_atoms=8, max_merged_length=2048,
    )
    assert tokenizer.decode(sample["text_labels"][sample["text_labels"] != -100]) == (
        '{"Ef_per_atom": 0.0977878227}<|im_end|>'
    )
    assert "Property name: Ef_per_atom." in tokenizer.decode(sample["text"])
    assert tokenizer.decode(sample["text"]).count("<crystal_start><crystal_end>") == 1


@pytest.mark.parametrize("value", ["", "nan", "inf", "not a number", None, True, 10**400])
def test_alm_property_rejects_missing_or_invalid_targets(value):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    with pytest.raises(ValueError, match="finite number"):
        format_alm_property(
            {"band_gap": value}, "band_gap", torch.ones(1, 256), tokenizer,
            max_crystal_atoms=8, max_merged_length=2048,
        )


def test_alm_property_rejects_unsafe_names():
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    with pytest.raises(ValueError, match="property name"):
        format_alm_property(
            {}, "<crystal_start>", torch.ones(1, 256), tokenizer,
            max_crystal_atoms=8, max_merged_length=2048,
        )


@pytest.mark.parametrize("with_input", [False, True])
def test_alm_edit_prompt_formats_atom_tokens_without_target_leakage(with_input):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    record = {
        "user_prompt": "<atoms>\nEdit this crystal." if with_input else "Generate a crystal.",
        "assistant_anchor": "Structure: ",
        "atoms_struct": {"elements": ["SECRET_TARGET"]},
    }
    features = torch.ones(3, 256) if with_input else None
    if with_input:
        record["input_atoms_struct"] = {"elements": ["H", "H", "H"]}
    kwargs = {"crystal": features, "max_crystal_atoms": 1, "max_merged_length": 2048}
    sample = format_alm_edit_prompt(record, tokenizer, **kwargs)
    decoded = tokenizer.decode(sample["text"])
    assert "SECRET_TARGET" not in decoded
    assert all(decoded.count(f"[atoms_{i}]") == 1 for i in range(8))
    assert decoded.count("<crystal_start><crystal_end>") == int(with_input)
    assert set(sample) == ({"text", "crystal"} if with_input else {"text"})
    merged_length = len(sample["text"]) - int(with_input)
    format_alm_edit_prompt(record, tokenizer, **(kwargs | {"max_merged_length": merged_length}))
    with pytest.raises(ValueError, match="merged length"):
        format_alm_edit_prompt(record, tokenizer, **(kwargs | {"max_merged_length": merged_length - 1}))


@pytest.mark.parametrize(("record", "crystal"), [
    ({"user_prompt": "<atoms> edit", "assistant_anchor": ""}, None),
    ({"user_prompt": "edit", "assistant_anchor": "", "input_atoms_struct": {}}, torch.ones(1, 256)),
    ({"user_prompt": "<atoms> edit", "assistant_anchor": "", "input_atoms_struct": {}}, None),
    ({"user_prompt": "edit [atoms_0]", "assistant_anchor": ""}, None),
    ({"user_prompt": "edit", "assistant_anchor": "<crystal_start>"}, None),
    ({"user_prompt": "<atoms> edit", "assistant_anchor": "", "input_atoms_struct": {}}, torch.empty(0, 256)),
    ({"user_prompt": "<atoms> edit", "assistant_anchor": "",
      "input_atoms_struct": {"elements": ["H", "H"]}}, torch.ones(1, 256)),
])
def test_alm_edit_rejects_bad_prompt_or_mismatched_crystal(record, crystal):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    with pytest.raises(ValueError):
        format_alm_edit_prompt(
            record, tokenizer, crystal=crystal, max_crystal_atoms=8, max_merged_length=2048,
        )


def test_alm_edit_requires_special_atom_tokens():
    tokenizer = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    with pytest.raises(ValueError, match="single special token"):
        format_alm_edit_prompt(
            {"user_prompt": "Generate a crystal.", "assistant_anchor": ""},
            tokenizer, max_crystal_atoms=8, max_merged_length=2048,
        )


@pytest.mark.parametrize(("formatter", "record", "prompt", "answer"), [
    (format_alm_camel, {
        "topic;": "Organic chemistry", "sub_topic": "Naming",
        "message_1": "What is this?", "message_2": "A compound.",
    }, "Topic: Organic chemistry / Naming", "A compound."),
    (format_alm_arxiv, {
        "title": "Crystal paper", "categories": "cond-mat", "abstract": "A study.",
    }, "Title: Crystal paper\nCategories: cond-mat\n\nAbstract:", "A study."),
])
def test_alm_text_task_prompts_labels_and_length(formatter, record, prompt, answer):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    sample = formatter(record, tokenizer, max_length=2048)
    assert prompt in tokenizer.decode(sample["text"])
    assert tokenizer.decode(sample["text_labels"][sample["text_labels"] != -100]) == answer + "<|im_end|>"
    assert set(sample) == {"text", "text_labels"}
    formatter(record, tokenizer, max_length=len(sample["text"]))
    with pytest.raises(ValueError, match="exceeds max_length"):
        formatter(record, tokenizer, max_length=len(sample["text"]) - 1)


@pytest.mark.parametrize(("formatter", "record"), [
    (format_alm_camel, {"message_1": "Question", "message_2": ""}),
    (format_alm_camel, {"message_1": "Question", "message_2": "Answer", "topic;": 0}),
    (format_alm_camel, {"message_1": "<crystal_start>", "message_2": "Answer"}),
    (format_alm_arxiv, {"title": "Title", "categories": [], "abstract": "Answer"}),
    (format_alm_arxiv, {"title": "Title", "categories": "", "abstract": ""}),
])
def test_alm_text_tasks_reject_invalid_records(formatter, record):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    with pytest.raises(ValueError):
        formatter(record, tokenizer, max_length=2048)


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
