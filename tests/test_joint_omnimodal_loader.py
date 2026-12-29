"""Unit tests for ALM text dataset, Edit split filtering, and homogeneous joint loading."""

from __future__ import annotations

import io
import json
import tarfile
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

pytest.importorskip("transformers")
from transformers import AutoTokenizer

from src.config import ModelConfig
from src.data.alm_dataset import ALMEditDataset, ALMTextDataset
from src.data.alm_splits import EditSplitFilter, structure_fingerprint
from src.data.joint_omnimodal import HomogeneousJointLoader
from src.decoders import RegressionDecoder
from src.model import UnifiedTransformer
from tools.build_olmo_omnimodal_tokenizer import DESTINATION

pytestmark = pytest.mark.unit


def _tar(path, rows):
    with tarfile.open(path, "w") as archive:
        for i, rec in enumerate(rows):
            payload = json.dumps({"record": rec}).encode()
            info = tarfile.TarInfo(f"{i:012}.json")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def test_alm_text_dataset_deduplicates_and_preserves_assistant_only_labels(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    camel_tar = tmp_path / "camel.tar"
    _tar(
        camel_tar,
        [
            {"message_1": "What is SiO2?", "message_2": "Quartz."},
            {"message_1": "What is SiO2?", "message_2": "Quartz."},  # duplicate
            {"message_1": "What is NaCl?", "message_2": "Halite."},
        ],
    )
    ds = ALMTextDataset([camel_tar], tokenizer, kind="camel", max_length=256, rank=0, world_size=1)
    items = list(ds)
    assert len(items) == 2
    decoded = [tokenizer.decode(it["text_labels"][it["text_labels"] != -100]) for it in items]
    assert decoded == ["Quartz.<|im_end|>", "Halite.<|im_end|>"]


def test_mascqa_text_dataset_partitions_one_shard_across_ranks(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    shard = tmp_path / "mascqa.tar"
    _tar(shard, [
        {"question": f"Question {i}?", "answer": str(i)}
        for i in range(8)
    ])
    outputs = []
    for rank in range(2):
        dataset = ALMTextDataset(
            [shard], tokenizer, kind="mascqa", max_length=256,
            rank=rank, world_size=2, allow_record_sharding=True,
        )
        outputs.extend(
            tokenizer.decode(item["text_labels"][item["text_labels"] != -100])
            for item in dataset
        )
    assert sorted(outputs) == [f"{i}<|im_end|>" for i in range(8)]


def test_alm_edit_dataset_applies_split_filter(tmp_path):
    pytest.importorskip("ase")
    tokenizer = AutoTokenizer.from_pretrained(DESTINATION, local_files_only=True)
    cell = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
    s1 = {"elements": ["Na", "Cl"], "lattice_mat": cell, "coords": [[0, 0, 0], [0.5, 0.5, 0.5]], "cartesian": False}
    s2 = {"elements": ["Fe", "O"], "lattice_mat": cell, "coords": [[0, 0, 0], [0.5, 0.5, 0.5]], "cartesian": False}
    shard = tmp_path / "csp.tar"
    _tar(
        shard,
        [
            {"row_id": "eval-0", "user_prompt": "Gen 1", "assistant_anchor": "", "atoms_struct": s2},
            {"row_id": "train-0", "user_prompt": "Gen 2", "assistant_anchor": "", "atoms_struct": s1},
            {"row_id": "train-0", "user_prompt": "Gen 2", "assistant_anchor": "", "atoms_struct": s1},
        ],
    )
    filt = EditSplitFilter(eval_row_ids={"eval-0"})
    ds = ALMEditDataset(
        [(shard, None)],
        tokenizer,
        checkpoint_sha256="a" * 64,
        max_crystal_atoms=8,
        max_merged_length=256,
        rank=0,
        world_size=1,
        skip_invalid_targets=True,
        split_filter=filt,
    )
    items = list(ds)
    assert len(items) == 1
    assert filt.stats["dropped_eval_row_id"] == 1
    assert filt.stats["dropped_train_dup"] == 1


def test_homogeneous_joint_loader_microbatch_and_step_modes():
    loaders = {
        "text_lm": [{"text": torch.tensor([[1, 2]])}],
        "alm_edit/atomtxt": [{"text": torch.tensor([[3, 4]])}],
    }
    # Default mode ("microbatch") mixes sources across grad_accum microbatches while staying rank-synced.
    mb_a = list(
        HomogeneousJointLoader(
            loaders, {"text_lm": 0.5, "alm_edit/atomtxt": 0.5}, seed=7, grad_accum_steps=4, max_steps=4
        )
    )
    mb_b = list(
        HomogeneousJointLoader(
            loaders, {"text_lm": 0.5, "alm_edit/atomtxt": 0.5}, seed=7, grad_accum_steps=4, max_steps=4
        )
    )
    assert len(mb_a) == 16
    assert [b["_source_id"] for b in mb_a] == [b["_source_id"] for b in mb_b]
    assert any(
        len({b["_source_id"] for b in mb_a[i : i + 4]}) > 1 for i in range(0, 16, 4)
    )

    # Explicit "step" mode holds one source constant across all grad_accum microbatches.
    step_batches = list(
        HomogeneousJointLoader(
            loaders,
            {"text_lm": 0.5, "alm_edit/atomtxt": 0.5},
            seed=7,
            grad_accum_steps=2,
            max_steps=6,
            sample_every="step",
        )
    )
    assert len(step_batches) == 12
    for i in range(0, 12, 2):
        assert step_batches[i]["_source_id"] == step_batches[i + 1]["_source_id"]
    # Bucketed source maps to parent task_id.
    edit_batches = [b for b in step_batches if b["_source_id"] == "alm_edit/atomtxt"]
    assert edit_batches and all(b["_task_id"] == "alm_edit" for b in edit_batches)

    with pytest.raises(ValueError, match="sample_every"):
        HomogeneousJointLoader(loaders, {"text_lm": 1.0}, seed=1, sample_every="sample")
    with pytest.raises(ValueError, match="Missing dataloader"):
        HomogeneousJointLoader({"text_lm": []}, {"text_lm": 0.5, "alm_core": 0.5}, seed=1)
    with pytest.raises(ValueError, match="zero batches"):
        list(HomogeneousJointLoader({"text_lm": []}, {"text_lm": 1.0}, seed=1, max_steps=1))


def test_homogeneous_batches_of_all_seven_routes_run_in_sequence(offline_hf):
    class _StubBackbone(nn.Module):
        def __init__(self, vocab_size=64, hidden_size=8):
            super().__init__()
            self._embed = nn.Embedding(vocab_size, hidden_size)
            self.config = MagicMock(hidden_size=hidden_size)
            self.dtype = torch.float32

        def get_input_embeddings(self):
            return self._embed

        def forward(self, inputs_embeds, attention_mask=None, output_hidden_states=False, **_kw):
            out = MagicMock()
            B, T, _ = inputs_embeds.shape
            out.logits = inputs_embeds.sum(-1, keepdim=True) * 0.0 + torch.randn(B, T, 64)
            out.hidden_states = (inputs_embeds,) if output_hidden_states else None
            return out

    class _StubAux(nn.Module):
        def forward(self, hidden, targets=None, **_kw):
            return hidden, torch.tensor(0.5, device=hidden.device)

    backbone = _StubBackbone()
    tok = MagicMock()
    tok.__len__ = lambda self=None: 64
    tok.pad_token_id = 0
    cfg = ModelConfig(
        d_model=8,
        llm_backbone_id="fixture",
        modalities=["text", "crystal"],
        is_interleaved_qa=True,
        modality_start_end_token_indices={"crystal": (60, 61)},
        max_crystal_atoms=4,
    )
    with (
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=backbone),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tok),
    ):
        model = UnifiedTransformer(cfg).eval()
    model.decoders["time_series"] = _StubAux()
    model.decoders["dna_expression"] = RegressionDecoder(8, 1, pool="last")
    model.decoders["crystal"] = _StubAux()

    text = torch.tensor([[5, 6, 7, 8]])
    labels = torch.tensor([[-100, -100, 7, 8]])
    routes = [
        ("text_lm", {"text": text, "text_labels": labels}, ["text"]),
        ("alm_core", {"text": torch.tensor([[5, 60, 61, 7, 8]]), "text_labels": torch.tensor([[-100, -100, -100, 7, 8]]), "crystal": [torch.ones(2, 256)]}, ["text"]),
        ("alm_edit", {"text": text, "text_labels": labels, "crystal_target": [{"atomic_numbers": [11, 17]}]}, ["crystal"]),
        ("scits_qa", {"text": text, "text_labels": labels}, ["text"]),
        ("scits_forecast", {"text": text, "text_labels": labels, "time_series_target": torch.zeros(1, 4, 1)}, ["time_series"]),
        ("kegg_qa", {"text": text, "text_labels": labels}, ["text"]),
        ("dream_expr", {"text": text, "text_labels": labels, "dna_expression_target": torch.tensor([[1.2]])}, ["dna_expression"]),
    ]
    with patch.object(UnifiedTransformer, "_resolve_pad_id", lambda self: 0):
        for task_id, batch, expected_components in routes:
            _, loss = model(batch, task_id=task_id)
            assert torch.isfinite(loss), f"{task_id} produced non-finite loss"
            assert list(model.last_loss_components) == expected_components


def test_compile_inputs_supports_single_dna_reference_for_dream(offline_hf):
    class _StubDNA(nn.Module):
        def forward(self, x):
            ids = x["input_ids"] if isinstance(x, dict) else x
            return torch.ones(ids.shape[0], ids.shape[1], 8)

        def tokens_per_instance(self):
            return 3

    class _StubBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self._embed = nn.Embedding(64, 8)
            self.config = MagicMock(hidden_size=8)
            self.dtype = torch.float32

        def get_input_embeddings(self):
            return self._embed

        def forward(self, inputs_embeds, attention_mask=None, output_hidden_states=False, **_kw):
            out = MagicMock()
            out.logits = torch.zeros(inputs_embeds.shape[0], inputs_embeds.shape[1], 64)
            out.hidden_states = (inputs_embeds,) if output_hidden_states else None
            return out

    tok = MagicMock()
    tok.__len__ = lambda self=None: 64
    tok.pad_token_id = 0
    cfg = ModelConfig(
        d_model=8,
        llm_backbone_id="fixture",
        modalities=["text"],
        is_interleaved_qa=True,
        modality_start_end_token_indices={"dna_reference": (50, 51)},
        output_decoders=["text", "dna_expression"],
        decoder_configs={"dna_expression": {"pool": "dna_span"}},
    )
    with (
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=_StubBackbone()),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tok),
    ):
        model = UnifiedTransformer(cfg).eval()
    model.config.modalities = ["text", "dna"]
    model.encoders["dna"] = _StubDNA()
    model.projectors["dna"] = nn.Linear(8, 8)

    batch = {
        "text": torch.tensor([[5, 50, 51, 6]]),
        "dna": {"dna_reference": (torch.ones(1, 3, dtype=torch.long), torch.ones(1, 3, dtype=torch.long))},
    }
    with patch.object(UnifiedTransformer, "_resolve_pad_id", lambda self: 0):
        res = model.forward_outputs(
            batch,
            targets={"dna_expression": torch.tensor([[1.5]])},
            requested_outputs=["dna_expression"],
        )
    assert torch.isfinite(res.losses["dna_expression"])
