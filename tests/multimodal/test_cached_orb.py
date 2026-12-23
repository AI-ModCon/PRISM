"""Cached OrbV3 feature batching; these tests do not run the pretrained model."""

import pytest
import torch

from src.encoders.orb import CachedOrbV3Encoder
from src.modules.projector import ModalityProjector


@pytest.fixture
def crystal_model(monkeypatch):
    from torch import nn
    import src.model as model_module
    from src.config import ModelConfig

    class TextEncoder(nn.Module):
        def __init__(self, d_text):
            super().__init__()
            self.embedding = nn.Embedding(64, d_text)

        def forward(self, ids):
            return self.embedding(ids)

    monkeypatch.setattr(model_module, "TextEncoder", TextEncoder)
    config = ModelConfig(
        modalities=["text", "crystal"], is_interleaved_qa=True,
        d_text=4, d_model=4, vocab_size=64, num_heads=1, num_layers=1, num_experts=1,
        modality_start_end_token_indices={"crystal": (30, 31)},
        projector_norm_mode="l2_token", projector_overrides={"crystal": {"target_norm": 0.5}},
        max_crystal_atoms=8,
    )
    model = model_module.UnifiedTransformer(config)
    model.eval()
    monkeypatch.setattr(model, "_resolve_pad_id", lambda: 0)
    return model


def test_model_splices_only_valid_atom_features_and_keeps_loss_alignment(crystal_model):
    from src.connectors import BackboneFeatures, build_readout
    from src.decoders.conditioning import compile_inputs

    ids = torch.tensor([[2, 30, 31, 3, 4], [2, 30, 31, 3, 4], [2, 3, 4, 0, 0]])
    labels = torch.tensor([[-100, -100, -100, 3, 4], [-100, -100, -100, 3, 4], [-100, 3, 4, -100, -100]])
    atoms = [torch.randn(2, 256), torch.randn(4, 256), torch.empty(0, 256)]
    inputs = {"text": ids, "text_labels": labels, "crystal": atoms}
    embeddings = crystal_model._process_multimodal_embeddings(inputs)
    x, mask, _, merged_labels = crystal_model._forward_interleave_qa(
        inputs, embeddings, modality_pad_masks=crystal_model._modality_pad_masks,
    )
    assert mask.sum(dim=1).tolist() == [5, 7, 3]
    assert merged_labels.tolist() == [
        [-100, -100, -100, 3, 4, -100, -100],
        [-100, -100, -100, -100, -100, 3, 4],
        [-100, 3, 4, -100, -100, -100, -100],
    ]
    structured_x, structured_mask, spans, positions = compile_inputs(crystal_model, inputs, embeddings)
    torch.testing.assert_close(structured_x, x)
    assert torch.equal(structured_mask, mask.bool())
    assert spans["crystal"] == [[(1, 3)], [(1, 5)], []]
    assert positions.tolist() == [[0, -1, -1, 3, 4], [0, -1, -1, 5, 6], [0, 1, 2, -1, -1]]
    token_ids = torch.full(structured_mask.shape, -1)
    valid = positions >= 0
    rows = torch.arange(len(ids))[:, None].expand_as(ids)
    token_ids[rows[valid], positions[valid]] = ids[valid]
    readout = build_readout({"positions": "token_ids", "token_ids": [3, 4]}, d_model=4)
    result = readout(BackboneFeatures(structured_x, structured_mask, token_ids=token_ids))
    assert result.source_positions.tolist() == [[3, 4], [5, 6], [1, 2]]
    x.sum().backward()
    assert crystal_model.projectors["crystal"].fc1.weight.grad.abs().sum() > 0
    assert crystal_model.projectors["crystal"].target_norm == 0.5


def test_crystal_projection_is_invariant_to_batch_padding(crystal_model):
    short, long = torch.randn(2, 256), torch.randn(6, 256)
    mixed = crystal_model._process_multimodal_embeddings(
        {"text": torch.tensor([[2], [2]]), "crystal": [short, long]}
    )
    alone = crystal_model._process_multimodal_embeddings(
        {"text": torch.tensor([[2]]), "crystal": [short]}
    )
    torch.testing.assert_close(dict(mixed)["crystal"][0, :2], dict(alone)["crystal"][0])


def test_all_text_only_batch_with_empty_crystals(crystal_model):
    inputs = {
        "text": torch.tensor([[2, 3], [2, 4]]),
        "text_labels": torch.tensor([[-100, 3], [-100, 4]]),
        "crystal": [torch.empty(0, 256), torch.empty(0, 256)],
    }
    embeddings = crystal_model._process_multimodal_embeddings(inputs)
    assert dict(embeddings)["crystal"].shape == (2, 0, 4)
    _, mask, _, labels = crystal_model._forward_interleave_qa(
        inputs, embeddings, crystal_model._modality_pad_masks
    )
    assert mask.tolist() == [[1, 1], [1, 1]]
    assert torch.equal(labels, inputs["text_labels"])


def test_nonempty_crystal_requires_configured_markers(crystal_model):
    crystal_model.config.modality_start_end_token_indices = {}
    inputs = {
        "text": torch.tensor([[2, 3]]),
        "text_labels": torch.tensor([[-100, 3]]),
        "crystal": [torch.randn(2, 256)],
    }
    embeddings = crystal_model._process_multimodal_embeddings(inputs)
    with pytest.raises(ValueError, match="configured crystal marker"):
        crystal_model._forward_interleave_qa(inputs, embeddings, crystal_model._modality_pad_masks)


@pytest.mark.parametrize("kind", ["multimodal", "bucketed"])
def test_collators_keep_ragged_crystals_and_reject_missing_samples(kind):
    from types import SimpleNamespace
    from src.data.collate import BucketedCollator, MultimodalCollator

    tokenizer = SimpleNamespace(pad_token_id=0)
    collator = MultimodalCollator(tokenizer) if kind == "multimodal" else BucketedCollator(tokenizer)
    samples = [
        {"text": torch.tensor([2]), "crystal": torch.randn(2, 256)},
        {"text": torch.tensor([2, 3]), "crystal": torch.randn(4, 256)},
    ]
    result = collator(samples)
    assert sorted(t.shape[0] for t in result["crystal"]) == [2, 4]
    for text, crystal in zip(result["text"], result["crystal"]):
        assert (text != 0).sum().item() == {2: 1, 4: 2}[len(crystal)]
    with pytest.raises(ValueError, match="Every sample"):
        collator([samples[0], {"text": torch.tensor([2])}])


@pytest.mark.parametrize("mask", [None, torch.tensor([[False, True, False]])])
def test_crystal_rejects_missing_or_non_right_padded_mask(crystal_model, mask):
    inputs = {
        "text": torch.tensor([[2, 30, 31, 3]]),
        "text_labels": torch.tensor([[-100, -100, -100, 3]]),
        "crystal": [torch.randn(3, 256)],
    }
    embeddings = crystal_model._process_multimodal_embeddings(inputs)
    with pytest.raises(ValueError, match="padding"):
        crystal_model._forward_interleave_qa(inputs, embeddings, {"crystal": mask})


def test_crystal_configuration_rejects_batch_dependent_normalization(monkeypatch):
    from torch import nn
    import src.model as model_module
    from src.config import ModelConfig

    monkeypatch.setattr(model_module, "TextEncoder", lambda **kwargs: nn.Identity())
    config = ModelConfig(
        modalities=["text", "crystal"], is_interleaved_qa=True,
        d_text=4, d_model=4, num_heads=1, num_layers=1, num_experts=1,
        projector_overrides={"crystal": {"norm_mode": "l2_sequence"}},
    )
    with pytest.raises(ValueError, match="per-token normalization"):
        model_module.UnifiedTransformer(config)


@pytest.mark.parametrize(
    "ids,atom_count",
    [([2, 3, 4], 2), ([2, 30, 31], 0), ([30, 31, 30, 31], 2)],
)
def test_crystal_marker_count_must_match_input(crystal_model, ids, atom_count):
    inputs = {
        "text": torch.tensor([ids]),
        "text_labels": torch.full((1, len(ids)), -100),
        "crystal": [torch.randn(atom_count, 256), torch.randn(1, 256)],
    }
    if atom_count == 0:
        inputs["crystal"] = [torch.empty(0, 256), torch.randn(1, 256)]
        inputs["text"] = torch.tensor([ids, [2] * len(ids)])
        inputs["text_labels"] = torch.full((2, len(ids)), -100)
    else:
        inputs["crystal"] = [inputs["crystal"][0]]
    embeddings = crystal_model._process_multimodal_embeddings(inputs)
    with pytest.raises(ValueError, match="marker pair"):
        crystal_model._forward_interleave_qa(inputs, embeddings, crystal_model._modality_pad_masks)


def test_cached_orb_preserves_per_atom_order_caps_and_masks_padding():
    encoder = CachedOrbV3Encoder(max_atoms=3)
    first = torch.arange(5 * 256, dtype=torch.float32).reshape(5, 256).requires_grad_()
    second = torch.full((1, 256), 7.0)
    empty = torch.empty(0, 256)
    result = encoder([first, second, empty])
    assert result.shape == (3, 3, 256)
    torch.testing.assert_close(result[0], first[:3].detach())
    torch.testing.assert_close(result[1, 0], second[0])
    assert encoder._last_pad_mask.tolist() == [[False, False, False], [False, True, True], [True, True, True]]
    projector = ModalityProjector(256, 8, norm_mode="none", modality_embed_pos="none")
    projector(result).sum().backward()
    assert first.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in projector.parameters())


@pytest.mark.parametrize(
    "values",
    [
        [],
        [torch.zeros(2, 255)],
        [torch.zeros(256)],
        [torch.zeros(1, 256, dtype=torch.long)],
        [torch.full((1, 256), float("nan"))],
        [torch.zeros(1, 256), torch.zeros(1, 256, dtype=torch.float64)],
    ],
)
def test_cached_orb_rejects_invalid_batches(values):
    with pytest.raises(ValueError):
        CachedOrbV3Encoder(max_atoms=3)(values)


@pytest.mark.parametrize("max_atoms", [0, -1, True])
def test_cached_orb_rejects_invalid_atom_cap(max_atoms):
    with pytest.raises(ValueError, match="max_atoms"):
        CachedOrbV3Encoder(max_atoms=max_atoms)
