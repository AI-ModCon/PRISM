"""Merge of fixed-size protein and GO-graph slots into the text stream (BioReason-Pro prompt layout)."""

import pytest
import torch
from src.config import ModelConfig
from src.encoders.base import ModalityEncoder
from src.model import UnifiedTransformer

pytestmark = [pytest.mark.unit, pytest.mark.multimodal]

PROT, GO = (50000, 50001), (50002, 50003)
D = 3


class _Slot(ModalityEncoder):
    def __init__(self, n):
        super().__init__(output_dim=D)
        self.n = n

    def tokens_per_instance(self):
        return self.n

    def forward(self, x):
        return x


def _model(prot_tokens=4, go_tokens=2):
    cfg = ModelConfig(d_model=D, num_layers=1, num_heads=1, num_experts=1, vocab_size=128, d_text=D, modalities=["text"])
    cfg.modality_start_end_token_indices = {"protein": PROT, "go_graph": GO}
    m = UnifiedTransformer(cfg)
    m.config.modalities = ["text", "protein", "go_graph"]
    m.encoders["protein"], m.encoders["go_graph"] = _Slot(prot_tokens), _Slot(go_tokens)
    return m


def _merge(m, ids, meta, prot, go):
    emb = torch.arange(ids.numel() * D, dtype=torch.float32).reshape(*ids.shape, D) + 20
    return m._merge_text_input_ids_with_modality_embeds(
        input_ids=ids, input_embeds=emb,
        embeddings_list=[("text", emb), ("protein", prot), ("go_graph", go)], metadata=meta, pad_id=0,
    )


def test_protein_and_go_slots_expand_and_labels_cover_only_the_answer():
    m = _model(prot_tokens=4, go_tokens=2)
    # <sys> Protein: [P] GO: [G] question <assistant> answer answer eos
    ids = torch.tensor([[101, PROT[0], PROT[1], 102, GO[0], GO[1], 103, 104, 7, 8, 9]])
    prompt_len, target_len = 8, 3  # tokens up to and including 104 form the prompt (placeholder tokens count)
    prot = torch.full((1, 4, D), 1000.0)
    go = torch.full((1, 2, D), 2000.0)
    emb, mask, pos, labels = _merge(m, ids, [f"{prompt_len} {target_len}"], prot, go)
    assert emb.shape == (1, 11 - 4 + 4 + 2, D) and int(mask.sum()) == emb.shape[1]
    assert int((emb == 1000.0).all(-1).sum()) == 4 and int((emb == 2000.0).all(-1).sum()) == 2
    supervised = labels[0][labels[0] != -100].tolist()
    assert supervised == [7, 8, 9]  # reasoning/answer only: no placeholder, protein or GO slot is supervised
    assert labels[0, -3:].tolist() == [7, 8, 9]


def test_sample_without_spans_in_a_mixed_batch_gets_no_protein_tokens():
    m = _model(prot_tokens=4, go_tokens=2)
    with_spans = [101, PROT[0], PROT[1], GO[0], GO[1], 103, 7, 0]
    without = [101, 102, 103, 104, 105, 106, 7, 0]
    ids = torch.tensor([with_spans, without])
    prot, go = torch.ones(2, 4, D) * 1000, torch.ones(2, 2, D) * 2000
    emb, mask, _, labels = _merge(m, ids, ["6 1", "6 1"], prot, go)
    n_prot = (emb == 1000.0).all(-1).sum(-1).tolist()
    n_go = (emb == 2000.0).all(-1).sum(-1).tolist()
    assert n_prot == [4, 0] and n_go == [2, 0]
    assert mask.sum(-1).tolist() == [7 - 4 + 4 + 2, 7]


def test_projector_stage_sentinel_supervises_all_text():
    m = _model(prot_tokens=2, go_tokens=2)
    ids = torch.tensor([[101, PROT[0], PROT[1], 102, 103]])
    _, _, _, labels = _merge(m, ids, ["[bioreason_pro]"], torch.ones(1, 2, D), torch.ones(1, 2, D))
    assert sorted(labels[0][labels[0] != -100].tolist()) == [101, 102, 103]


def test_unconfigured_modality_without_placeholders_is_skipped_but_present_one_still_requires_features():
    m = _model(prot_tokens=2, go_tokens=2)
    m.config.modality_start_end_token_indices["dna_reference"] = (60000, 60001)
    m.config.modalities = ["text", "protein", "go_graph", "dna"]
    m.encoders["dna"] = _Slot(3)
    emb = torch.zeros(1, 5, D)
    # No DNA placeholders and no DNA features in the batch: allowed (a protein-only batch).
    ids = torch.tensor([[101, PROT[0], PROT[1], 102, 103]])
    m._merge_text_input_ids_with_modality_embeds(
        input_ids=ids, input_embeds=emb, embeddings_list=[("text", emb), ("protein", torch.ones(1, 2, D)),
                                                           ("go_graph", torch.ones(1, 2, D))],
        metadata=["3 2"], pad_id=0)
    # DNA placeholders present but no DNA features: still an error.
    ids = torch.tensor([[101, 60000, 60001, 102, 103]])
    with pytest.raises(ValueError, match="Missing embeddings for modality 'dna_reference'"):
        m._merge_text_input_ids_with_modality_embeds(
            input_ids=ids, input_embeds=emb, embeddings_list=[("text", emb), ("protein", torch.ones(1, 2, D)),
                                                               ("go_graph", torch.ones(1, 2, D))],
            metadata=["3 2"], pad_id=0)

