"""Batch cached per-atom OrbV3 features without running the Orb model."""

from collections.abc import Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from .base import ModalityEncoder


def cached_orb_lengths(features: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
    """Validate a right-padded feature batch and return per-row atom counts."""
    if (
        features.ndim != 3
        or pad_mask is None
        or pad_mask.shape != features.shape[:2]
        or pad_mask.dtype != torch.bool
        or pad_mask.device != features.device
    ):
        raise ValueError("Crystal features require a matching boolean padding mask")
    if (pad_mask[:, :-1] & ~pad_mask[:, 1:]).any():
        raise ValueError("Crystal feature padding must be right-aligned")
    return (~pad_mask).sum(dim=1)


class CachedOrbV3Encoder(ModalityEncoder):
    """Pad cached 256-dimensional OrbV3 node features for one crystal per row."""

    def __init__(self, max_atoms: int):
        if type(max_atoms) is not int or max_atoms < 1:
            raise ValueError("max_atoms must be a positive integer")
        super().__init__(output_dim=256)
        self.max_atoms = max_atoms

    def tokens_per_instance(self) -> int:
        raise ValueError("Cached OrbV3 has a variable number of tokens per crystal")

    def forward(self, inputs: torch.Tensor | Sequence[torch.Tensor]) -> torch.Tensor:
        self._last_pad_mask = None
        if isinstance(inputs, torch.Tensor):
            inputs = [inputs]
        if not isinstance(inputs, (list, tuple)) or not inputs:
            raise ValueError("Cached OrbV3 inputs must be a nonempty list of per-crystal tensors")
        rows = []
        for value in inputs:
            if (
                not isinstance(value, torch.Tensor)
                or value.ndim != 2
                or value.shape[1] != self.output_dim
                or not value.is_floating_point()
            ):
                raise ValueError("Each cached OrbV3 input must be a floating tensor of shape (N, 256)")
            if rows and (value.device != rows[0].device or value.dtype != rows[0].dtype):
                raise ValueError("Cached OrbV3 inputs must share a device and dtype")
            value = value[:self.max_atoms].detach()
            if not torch.isfinite(value).all():
                raise ValueError("Cached OrbV3 input contains non-finite features")
            rows.append(value)
        lengths = torch.tensor([len(row) for row in rows], device=rows[0].device)
        features = pad_sequence(rows, batch_first=True)
        self._last_pad_mask = torch.arange(features.shape[1], device=features.device)[None, :] >= lengths[:, None]
        return features
