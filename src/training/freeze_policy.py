"""Centralized omnimodal freeze-policy resolution and re-assertion."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

OMNIMODAL_REGIMES = ("maximal_frozen", "lora")

# BioReason SFT LoRA convention (src/conf/training/bioreason_sft.yaml).
OMNIMODAL_LORA_DEFAULTS: dict[str, object] = {
    "rank": 32,
    "alpha": 64.0,
    "dropout": 0.05,
    "target_modules": None,
}


def resolve_omnimodal_freeze_policy(
    model: nn.Module,
    *,
    regime: str,
    frozen_projectors: Sequence[str] = (),
    apply_lora: bool = False,
    lora_kwargs: Mapping[str, object] | None = None,
) -> dict[str, list[nn.Parameter]]:
    """Enforce omnimodal trainable groups and return disjoint parameter groups.

    Pretrained encoders, the base LLM backbone, and any pretrained decoder
    backbone (e.g. CSP MatterGen) stay frozen. Projectors (excluding
    ``frozen_projectors``), unpretrained decoder heads / adapters, row-masked
    new-token embeddings (when configured), and (under ``regime="lora"``) LoRA
    adapters are trainable.

    Safe to call again after tokenizer resize, LoRA wrapping, or checkpoint
    resume (with ``apply_lora=False`` once LoRA modules are already installed).
    """
    if regime not in OMNIMODAL_REGIMES:
        raise ValueError(
            f"Unknown omnimodal freeze regime {regime!r}; expected one of {OMNIMODAL_REGIMES}"
        )

    # 1. Freeze all pretrained modality encoders.
    encoders = getattr(model, "encoders", None)
    if encoders is not None:
        for param in encoders.parameters():
            param.requires_grad = False
        model._encoder_frozen_cache = {
            modality: not any(p.requires_grad for p in encoder.parameters())
            for modality, encoder in encoders.items()
        }

    # 2. Freeze base LLM backbone; optionally install/preserve LoRA adapters.
    lora_params: list[nn.Parameter] = []
    backbone = getattr(model, "backbone", None)
    if backbone is not None:
        for param in backbone.parameters():
            param.requires_grad = False
        if regime == "lora":
            if apply_lora:
                from src.utils.lora_utils import apply_lora_torchtune

                opts = {**OMNIMODAL_LORA_DEFAULTS, **(lora_kwargs or {})}
                model.backbone = apply_lora_torchtune(backbone, **opts)
                backbone = model.backbone
            else:
                for name, param in backbone.named_parameters():
                    if "lora_" in name:
                        param.requires_grad = True
            lora_params = [
                p for n, p in backbone.named_parameters() if "lora_" in n and p.requires_grad
            ]

    # 3. Re-assert row-masked trainable new-token embeddings after freeze/LoRA.
    new_token_params: list[nn.Parameter] = []
    if getattr(getattr(model, "config", None), "trainable_token_ids", None):
        new_token_params = model.configure_trainable_token_embeddings()

    # 4. Projectors: trainable unless explicitly listed in frozen_projectors.
    projector_params: list[nn.Parameter] = []
    projectors = getattr(model, "projectors", None)
    if projectors is not None:
        frozen_set = set(frozen_projectors)
        unknown = frozen_set - set(projectors)
        if unknown:
            raise ValueError(f"Unknown frozen_projectors: {sorted(unknown)}")
        for name, submodule in projectors.items():
            trainable = name not in frozen_set
            for param in submodule.parameters():
                param.requires_grad = trainable
                if trainable:
                    projector_params.append(param)

    # 5. Decoders: freeze pretrained diffusion backbones when supported; keep
    # unpretrained heads and bridge/conditioning adapters trainable.
    decoder_params: list[nn.Parameter] = []
    decoders = getattr(model, "decoders", None)
    if decoders is not None:
        for submodule in decoders.values():
            configure = getattr(submodule, "configure_training", None)
            if callable(configure):
                configure(train_diffusion=False)
            else:
                for param in submodule.parameters():
                    param.requires_grad = True
            decoder_params.extend(p for p in submodule.parameters() if p.requires_grad)

    groups = {
        "projectors": projector_params,
        "decoders": decoder_params,
        "new_token_embeddings": new_token_params,
        "lora": lora_params,
    }
    _assert_disjoint_and_complete(model, groups)
    return groups


def _assert_disjoint_and_complete(
    model: nn.Module, groups: dict[str, list[nn.Parameter]]
) -> None:
    seen: dict[int, str] = {}
    for group_name, params in groups.items():
        for p in params:
            pid = id(p)
            if pid in seen:
                raise RuntimeError(
                    f"Parameter appears in multiple freeze-policy groups: "
                    f"{seen[pid]!r} and {group_name!r}"
                )
            seen[pid] = group_name
    unaccounted = [
        name for name, p in model.named_parameters() if p.requires_grad and id(p) not in seen
    ]
    if unaccounted:
        raise RuntimeError(
            f"Unexpected trainable parameters outside freeze policy: {unaccounted}"
        )


def summarize_freeze_policy(
    model: nn.Module, groups: Mapping[str, Sequence[nn.Parameter]]
) -> dict[str, int]:
    """Return and log exact parameter counts per group and total."""
    summary = {name: sum(p.numel() for p in params) for name, params in groups.items()}
    summary["total_trainable"] = sum(summary.values())
    summary["total_params"] = sum(p.numel() for p in model.parameters())
    logger.info("Omnimodal freeze policy parameter counts: %s", summary)
    return summary


def isolate_token_embedding_optimizer_groups(model: nn.Module, optimizer) -> None:
    """Keep row-masked embeddings out of weight-decayed optimizer groups."""
    if not getattr(getattr(model, "config", None), "mask_modality_output_logits", False):
        return
    backbone = model.backbone
    embeddings = [backbone.get_input_embeddings()]
    output = backbone.get_output_embeddings()
    if output is not None and output.weight is not embeddings[0].weight:
        embeddings.append(output)
    weights = {id(layer.weight) for layer in embeddings if layer.weight.requires_grad}
    found = set()
    new_groups = []
    for group in optimizer.param_groups:
        selected = [param for param in group["params"] if id(param) in weights]
        if not selected:
            continue
        found.update(id(param) for param in selected)
        group["params"] = [param for param in group["params"] if id(param) not in weights]
        new_groups.append({
            **group, "params": selected, "name": "new_token_embeddings", "weight_decay": 0.0
        })
    if found != weights:
        raise ValueError("Cannot isolate row-masked token embeddings in the native optimizer")
    for group in new_groups:
        optimizer.add_param_group(group)


def clear_placeholder_optimizer_state(model: nn.Module, optimizer) -> None:
    """Keep newly frozen placeholder rows fixed after an optimizer-state resume."""
    if not getattr(getattr(model, "config", None), "mask_modality_output_logits", False):
        return
    ids = model._modality_output_token_ids()
    if not ids:
        return
    for group in optimizer.param_groups:
        if group.get("name") != "new_token_embeddings":
            continue
        if group.get("weight_decay", 0.0) != 0:
            raise ValueError("Row-masked token embeddings require zero optimizer weight decay")
        for param in group["params"]:
            if param.ndim != 2 or max(ids) >= param.shape[0]:
                raise ValueError("Cannot clear placeholder optimizer state for a sharded embedding")
            for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                state = optimizer.state.get(param, {}).get(name)
                if state is not None:
                    if state.shape != param.shape:
                        raise ValueError(f"Unexpected optimizer {name} shape for token embeddings")
                    state.index_fill_(0, torch.tensor(ids, device=state.device), 0)
