"""Cached OrbV3 feature batching; these tests do not run the pretrained model."""

import pytest
import torch

from src.encoders.orb import CachedOrbV3Encoder
from src.modules.projector import ModalityProjector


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
        [torch.empty(0, 256)],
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
