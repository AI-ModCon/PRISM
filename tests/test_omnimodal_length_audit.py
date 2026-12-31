import unicodedata

import pytest
import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from src.data.alm_tasks import (
    format_alm_arxiv, format_alm_camel, format_alm_describe, format_alm_edit_prompt,
    format_alm_mascqa, format_alm_narrative, format_alm_property,
)
from src.data.alm_dataset import _LLM4MAT_PROPERTIES, _NARRATIVE_PROPERTIES
from src.data.multimodal import clean_kegg_answer
from src.data.omnimodal_builder import KeggQADataset
from src.data.tulu3 import assign_tulu3_split, encode_tulu3_sft
from tools.scan_alm_core_text_lengths import formatted_texts
from tools.scan_omnimodal_text_lengths import (
    alm_core_length,
    alm_edit_length,
    is_tulu_train,
    kegg_length,
    tulu_length,
    _matches_scits_audit,
)


@pytest.fixture
def tokenizers():
    path = "tokenizers/prism-olmo-1b-omnimodal"
    return AutoTokenizer.from_pretrained(path, local_files_only=True), Tokenizer.from_file(f"{path}/tokenizer.json")


def test_scits_audit_accepts_only_verified_layout_rewrites():
    entry = {"name": "shard.tar", "source_sha256": "old", "output_sha256": "new"}
    manifest = {"history_layout_qualification": {"splits": {"shards": {"shards": [entry]}}}}
    assert _matches_scits_audit("shard.tar", "old", "old", {}, "", "")
    assert _matches_scits_audit("shard.tar", "new", "old", manifest, "pinned", "pinned")
    assert not _matches_scits_audit("shard.tar", "new", "old", manifest, "changed", "pinned")
    assert not _matches_scits_audit("shard.tar", "modified", "old", manifest, "pinned", "pinned")
    assert not _matches_scits_audit("shard.tar", "new", "different", manifest, "pinned", "pinned")
    manifest["history_layout_qualification"]["splits"]["shards"]["shards"].append(entry)
    assert not _matches_scits_audit("shard.tar", "new", "old", manifest, "pinned", "pinned")


def test_alm_audit_lengths_match_actual_formatters(tokenizers):
    hf, raw = tokenizers
    crystal = torch.zeros(3, 256)
    record = {"description": "A long crystal description. " * 1200}
    actual = format_alm_describe(record, crystal, hf, max_crystal_atoms=8, max_merged_length=100000)
    assert alm_core_length(raw, record) == len(actual["text"])
    for edit, features in (
        ({"user_prompt": "Generate a crystal.", "assistant_anchor": ""}, None),
        ({"user_prompt": "<atoms>\nDope this.", "assistant_anchor": "Structure:",
          "input_atoms_struct": {"elements": ["Na", "Cl", "Cl"]}}, crystal),
    ):
        actual = format_alm_edit_prompt(edit, hf, max_crystal_atoms=8,
                                        max_merged_length=100000, crystal=features)
        assert alm_edit_length(raw, edit) == len(actual["text"])


def test_tulu_audit_lengths_and_split_match_actual_formatter(tokenizers):
    hf, raw = tokenizers
    records = [
        {"id": f"example-{i}", "messages": [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Question " * (1 + i)},
            {"role": "assistant", "content": "Answer"},
            {"role": "user", "content": "Follow-up"},
            {"role": "assistant", "content": "Long answer " * (i + 1)},
        ]}
        for i in range(100)
    ]
    for record in records:
        assert is_tulu_train(record) == (assign_tulu3_split(record) == "train")
        actual = encode_tulu3_sft(record, hf, max_length=100000)
        assert tulu_length(raw, record) == len(actual["text"])
    invalid = {"messages": [{"role": "assistant", "content": ""}]}
    with pytest.raises(ValueError, match="assistant content"):
        tulu_length(raw, invalid)


@pytest.mark.parametrize("reasoning", ["", "A longer reasoning trace."])
def test_kegg_audit_length_matches_training_format(tokenizers, tmp_path, reasoning):
    hf, raw = tokenizers
    dataset = KeggQADataset(
        tmp_path, hf, None, dna_ref_tokens=("<dna_ref_start>", "<dna_ref_end>"),
        dna_var_tokens=("<dna_var_start>", "<dna_var_end>"),
        max_length=4096, max_dna_length=1024, rank=0, world_size=1,
    )
    item = {"question": "Which disease?", "answer": "Parkinson's disease", "reasoning": reasoning}
    user = dataset._render_prompt(item).removesuffix("<|assistant|>\n")
    answer = f"Answer: <answer>{clean_kegg_answer(item['answer'])}</answer>"
    if reasoning:
        assistant = f"<|assistant|>\n<think>\n{reasoning}\n</think>\n\n{answer}{dataset._eos}"
    else:
        assistant = f"<|assistant|>\n{answer}{dataset._eos}"
    assert kegg_length(raw, item) == len(hf.encode(user + assistant, add_special_tokens=False))


def test_additional_alm_core_audit_matches_formatters(tokenizers):
    hf, raw = tokenizers
    records = [
        ("arxiv", {"title": "Title", "categories": "physics", "abstract": "Abstract."}, format_alm_arxiv),
        ("camel", {"topic": "Science", "sub_topic": "Physics", "message_1": "Question?", "message_2": "Answer."}, format_alm_camel),
        ("mascqa", {"question": "Question?", "answer": "Answer."}, format_alm_mascqa),
    ]
    for kind, record, formatter in records:
        found = list(formatted_texts(raw, kind, record))
        assert found == [(f"alm_core/{kind}", len(formatter(record, hf, max_length=4096)["text"]))]
    record = {"gpt_text": "Narrative.", "gpt_explanation": "Applications."}
    found = dict(formatted_texts(raw, "narrative", record))
    for task, source in (("describe", "alm_core/describe"), ("applications", "alm_core/property_apps")):
        actual = format_alm_narrative(record, torch.zeros(3, 256), hf, task=task,
                                     max_crystal_atoms=8, max_merged_length=4096)
        assert found[source] == len(actual["text"])


def test_numeric_property_prompts_have_a_conservative_text_length_bound(tokenizers):
    hf, _ = tokenizers

    class RecordingTokenizer:
        def __init__(self):
            self.pieces = []

        def __getattr__(self, name):
            return getattr(hf, name)

        def encode(self, text, **kwargs):
            self.pieces.append(text)
            return hf.encode(text, **kwargs)

    names = {name for table in (_LLM4MAT_PROPERTIES, _NARRATIVE_PROPERTIES)
             for properties in table.values() for name in properties}
    for name in names:
        tokenizer = RecordingTokenizer()
        format_alm_property({name: 0.0}, name, torch.zeros(1, 256), tokenizer,
                            max_crystal_atoms=8, max_merged_length=4096)
        # Byte-level BPE cannot emit more tokens than normalized bytes. The
        # extra 256 bytes far exceed a finite binary64 float's JSON encoding.
        upper_bound = sum(len(unicodedata.normalize("NFC", s).encode()) for s in tokenizer.pieces) + 256
        assert upper_bound < 4096
