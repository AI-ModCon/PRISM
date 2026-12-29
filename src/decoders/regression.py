"""Regression output decoder.

Generalizes the VLA ``action_head`` (previously a hard-coded
``nn.Sequential`` + inline MSE in ``UnifiedTransformer``) into a reusable
``OutputDecoder``. It owns the MLP head and the canonical loss so callers
share one implementation; the VLA forward path sources its head and loss
from here, keeping behavior bit-identical.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..connectors import BackboneFeatures, PooledStateReadout
from .base import OutputDecoder
from .types import DecoderCondition


def regression_metrics(
    prediction: torch.Tensor, target: torch.Tensor
) -> dict[str, float]:
    """Compute MSE and Pearson r for scalar or vector regression outputs."""
    pred = prediction.detach().reshape(-1).to(dtype=torch.float64)
    targ = target.detach().reshape(-1).to(device=pred.device, dtype=torch.float64)
    if pred.shape != targ.shape or pred.numel() == 0:
        raise ValueError("prediction and target must be nonempty with matching element counts")
    mse = float(F.mse_loss(pred, targ).item())
    if pred.numel() < 2:
        return {"mse": mse, "pearson_r": float("nan")}
    pred_centered = pred - pred.mean()
    targ_centered = targ - targ.mean()
    denom = pred_centered.norm() * targ_centered.norm()
    if denom.item() == 0.0:
        return {"mse": mse, "pearson_r": float("nan")}
    pearson = float((pred_centered @ targ_centered / denom).clamp(-1.0, 1.0).item())
    return {"mse": mse, "pearson_r": pearson}


class RegressionDecoder(OutputDecoder):
    """MLP head predicting a continuous vector, trained with MSE.

    Mirrors the original VLA head exactly:
    ``Linear(in, in) -> ReLU -> Linear(in, out)``.

    For sequence-level tasks such as DREAM DNA expression regression, pass
    ``pool`` (``"dna_span"``, ``"last"``, or ``"mean"``) and optional
    train-split ``target_mean`` / ``target_std`` standardization parameters.
    """

    output_kind = "tensor"
    loss_kind = "mse"
    response_encoding = "tensor_b64"
    _VALID_POOLS = (None, "last", "mean", "dna_span")

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        pool: str | None = None,
        target_mean: float = 0.0,
        target_std: float = 1.0,
    ):
        super().__init__()
        if pool not in self._VALID_POOLS:
            raise ValueError(f"pool must be one of {self._VALID_POOLS}, got {pool!r}")
        if isinstance(target_mean, bool) or not isinstance(target_mean, (int, float)) or not math.isfinite(target_mean):
            raise ValueError(f"target_mean must be a finite number, got {target_mean!r}")
        if (
            isinstance(target_std, bool)
            or not isinstance(target_std, (int, float))
            or not math.isfinite(target_std)
            or target_std <= 0
        ):
            raise ValueError(f"target_std must be a finite positive number, got {target_std!r}")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.pool = pool
        self.target_mean = float(target_mean)
        self.target_std = float(target_std)
        self._readout = (
            PooledStateReadout(input_dim, pool=pool)
            if pool in ("last", "mean")
            else None
        )
        self.head = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, output_dim),
        )

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        # Accelerate resumes model state directly, bypassing PRISM's native
        # weights-only loader. Accept the former Sequential keys here so all
        # recursive load_state_dict callers retain the trained action head.
        for name in self.head.state_dict():
            legacy_key = prefix + name
            current_key = prefix + "head." + name
            if legacy_key not in state_dict:
                continue
            if current_key in state_dict:
                error_msgs.append(
                    f"Ambiguous regression checkpoint contains both {legacy_key!r} "
                    f"and {current_key!r}"
                )
                continue
            state_dict[current_key] = state_dict.pop(legacy_key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def predict(self, features: torch.Tensor) -> torch.Tensor:
        """Run the head on already-pooled features ``(B, input_dim)``."""
        return self.head(features)

    @staticmethod
    def loss_terms(
        prediction: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Canonical regression loss.

        Returns ``(loss, per_dim_loss)`` computed the same two-stage way as
        the original VLA path (``mean(dim=0)`` then ``mean()``), so any
        caller — generic ``forward`` or the VLA orchestration — gets
        identical numbers.
        """
        per_dim = F.mse_loss(prediction, target, reduction="none").mean(dim=0)
        loss = per_dim.mean()
        return loss, per_dim

    def destandardize(self, prediction: torch.Tensor) -> torch.Tensor:
        """Map standardized predictions back to original target units."""
        if self.target_mean == 0.0 and self.target_std == 1.0:
            return prediction
        if prediction.dtype in (torch.float16, torch.bfloat16):
            prediction = prediction.float()
        return prediction * self.target_std + self.target_mean

    def _pool_sequence(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        modality_spans: dict | None = None,
    ) -> torch.Tensor:
        if self.pool is None:
            raise ValueError(
                "3D hidden_states require an explicit pool mode ('last', 'mean', or 'dna_span')"
            )
        batch_size, seq_len, width = hidden_states.shape
        if width != self.input_dim:
            raise ValueError(
                f"hidden_states width {width} != input_dim {self.input_dim}"
            )
        mask = (
            torch.ones(batch_size, seq_len, dtype=torch.bool, device=hidden_states.device)
            if attention_mask is None
            else attention_mask.to(device=hidden_states.device, dtype=torch.bool)
        )
        if self._readout is not None:
            features = BackboneFeatures(hidden_states=hidden_states, attention_mask=mask)
            return self._readout(features).tokens.squeeze(1)

        # pool == "dna_span": mean over DNA span positions per example.
        spans_by_row = None
        if isinstance(modality_spans, dict):
            spans_by_row = modality_spans.get("dna")
            if spans_by_row is None:
                spans_by_row = modality_spans.get("dna_reference")
        if spans_by_row is None or len(spans_by_row) != batch_size:
            raise ValueError("dna_span pooling requires modality_spans['dna'] for every example")
        pooled = []
        for b in range(batch_size):
            row_mask = torch.zeros(seq_len, dtype=torch.bool, device=hidden_states.device)
            for start, end in spans_by_row[b]:
                if start < end:
                    row_mask[start:end] = True
            row_mask = row_mask & mask[b]
            count = int(row_mask.sum().item())
            if count == 0:
                raise ValueError(f"dna_span pooling found no valid DNA tokens for batch item {b}")
            pooled.append(hidden_states[b, row_mask].sum(dim=0) / count)
        return torch.stack(pooled, dim=0)

    def forward_condition(self, condition: DecoderCondition, targets=None, **kwargs):
        return self.forward(
            condition.hidden_states,
            targets=targets,
            attention_mask=condition.attention_mask,
            modality_spans=condition.modality_spans,
            **kwargs,
        )

    def generate_condition(self, condition: DecoderCondition, **kwargs):
        return self.generate(
            condition.hidden_states,
            attention_mask=condition.attention_mask,
            modality_spans=condition.modality_spans,
            **kwargs,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        targets: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        modality_spans: dict | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Predict from pooled or sequence features and (optionally) compute loss.

        Args:
            hidden_states: pooled features ``(B, input_dim)`` or sequence
                hidden states ``(B, L, input_dim)`` when ``pool`` is set.
            targets: regression target ``(B, output_dim)`` in original units
                (standardized internally when ``target_mean``/``target_std``
                are configured).
        """
        features = (
            self._pool_sequence(hidden_states, attention_mask, modality_spans)
            if hidden_states.ndim == 3
            else hidden_states
        )
        weight = self.head[0].weight
        if features.dtype != weight.dtype or features.device != weight.device:
            features = features.to(device=weight.device, dtype=weight.dtype)
        prediction = self.predict(features)
        if targets is None:
            return prediction, None
        target = targets.to(device=prediction.device, dtype=prediction.dtype)
        if target.shape != prediction.shape:
            raise RuntimeError(
                f"Regression target shape {tuple(target.shape)} != "
                f"prediction shape {tuple(prediction.shape)}"
            )
        if self.target_mean != 0.0 or self.target_std != 1.0:
            target = (target - self.target_mean) / self.target_std
        loss, _ = self.loss_terms(prediction, target)
        return prediction, loss

    @torch.no_grad()
    def generate(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        """Predict and map back to original target units."""
        prediction, _ = self.forward(hidden_states, targets=None, **kwargs)
        return self.destandardize(prediction)
