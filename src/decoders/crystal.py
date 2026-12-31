"""Crystal diffusion output decoder backed by MatterGen CSP (ALM Edit)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from ..connectors import BackboneFeatures, build_readout
from .base import OutputDecoder
from .mattergen_backend import MatterGenBackend
from .types import DecoderCondition


class CrystalDecoder(OutputDecoder):
    """ALM Edit crystal decoder: post-splice atom/context readout -> MatterGen CSP.

    Selects the configured ``[atoms_0..7]`` token states plus preceding context
    states after modality splicing and passes them live (no detach) into a
    ``MatterGenBackend``. Diffusion loss only.
    """

    output_kind = "diffusion"
    loss_kind = "diffusion"
    response_encoding = "cif"
    backend: Any

    def __init__(
        self,
        d_model: int,
        atom_token_ids: Sequence[int] | None = None,
        context_tokens: int = 128,
        backend: nn.Module | None = None,
        checkpoint_dir: str | None = None,
        checkpoint_sha256: str | None = None,
        ipa_init_mode: str = "C",
        ipa_c_scale: float = 0.001,
        bridge_out_proj_init_std: float = 0.0,
        readout: Mapping | None = None,
    ) -> None:
        super().__init__()
        if readout is not None and atom_token_ids is not None:
            raise ValueError("Specify either readout or atom_token_ids, not both")
        if readout is None:
            if atom_token_ids is None:
                raise ValueError(
                    "CrystalDecoder requires atom_token_ids (e.g. [atoms_0..7] IDs) or a readout config"
                )
            readout = {
                "positions": "token_ids",
                "token_ids": list(atom_token_ids),
                "context_tokens": context_tokens,
            }
        self.d_model = d_model
        self.readout = build_readout(readout, d_model=d_model)
        num_atom_tokens = len(getattr(self.readout, "token_ids", ())) or 8
        resolved_context = getattr(self.readout, "context_tokens", context_tokens)

        if backend is None:
            backend_kwargs: dict[str, Any] = {
                "checkpoint_dir": checkpoint_dir,
                "conditioning_dim": d_model,
                "context_tokens": resolved_context,
                "num_atom_tokens": num_atom_tokens,
                "ipa_init_mode": ipa_init_mode,
                "ipa_c_scale": ipa_c_scale,
                "bridge_out_proj_init_std": bridge_out_proj_init_std,
            }
            if checkpoint_sha256 is not None:
                backend_kwargs["checkpoint_sha256"] = checkpoint_sha256
            backend = MatterGenBackend(**backend_kwargs)
        if not isinstance(backend, nn.Module):
            raise TypeError("crystal backend must be an nn.Module")
        self.backend = backend

    def configure_training(self, *, train_diffusion: bool = False) -> CrystalDecoder:
        configure = getattr(self.backend, "configure_training", None)
        if callable(configure):
            configure(train_diffusion=train_diffusion)
        return self

    def _read_conditioning(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        token_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        mask = (
            torch.ones(hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
            if attention_mask is None
            else attention_mask.to(device=hidden_states.device, dtype=torch.bool)
        )
        features = BackboneFeatures(
            hidden_states=hidden_states,
            attention_mask=mask,
            token_ids=token_ids,
        )
        return self.readout(features).tokens

    def forward_condition(self, condition: DecoderCondition, targets=None, **kwargs):
        return self.forward(
            condition.hidden_states,
            targets=targets,
            attention_mask=condition.attention_mask,
            token_ids=condition.token_ids,
            **kwargs,
        )

    def generate_condition(self, condition: DecoderCondition, **kwargs):
        return self.generate(
            condition.hidden_states,
            attention_mask=condition.attention_mask,
            token_ids=condition.token_ids,
            **kwargs,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        targets: Any = None,
        attention_mask: torch.Tensor | None = None,
        token_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        conditioning = self._read_conditioning(hidden_states, attention_mask, token_ids)
        if targets is None:
            return conditioning, None
        return self.backend.training_step(conditioning, targets, **kwargs)

    @torch.no_grad()
    def generate(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_ids: torch.Tensor | None = None,
        *,
        num_samples: int = 1,
        **kwargs: Any,
    ) -> Any:
        conditioning = self._read_conditioning(hidden_states, attention_mask, token_ids)
        return self.backend.generate(conditioning, num_samples=num_samples, **kwargs)
