"""Per-source (per-task) held-out validation.

Shared by the native trainer (periodic ``held_out_validation_task`` perf
records) and ``applications/timeseries/eval_task_val_loss.py`` (offline
evaluation of a saved checkpoint), so both compute exactly the same loss.

Samples go through the training transform
(``ModalityAwareWebDatasetWrapper.transform_sample``), including forecast
targets, so numerical-task losses match the training objective rather than
being text cross-entropy only.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Iterator
from typing import Any

import torch

logger = logging.getLogger(__name__)


def _resolve_group_list(config: dict, groups: str | list[str]) -> list[str]:
    if isinstance(groups, str):
        if "," in groups:
            return [g for g in groups.split(",") if g]
        preset = config.get("presets", {}).get(groups)
        if preset is not None:
            return list(preset["groups"])
        return [groups]
    return list(groups)


def discover_validation_sources(
    dataset_config: dict | str,
    groups: str | list[str],
    dataset_root: str,
) -> dict[str, dict[str, Any]]:
    """Validation shards for every source in ``groups``.

    Presets are resolved to their groups but their weight overrides are
    ignored, so sources excluded from training (weight 0, e.g. the text source
    in a TEXT0 run) are still evaluated.

    Returns ``{source_name: {"shards": [...], "val_samples": int | None}}`` in
    config order. Sources without validation shards are dropped.
    """
    from src.data.multi_webdataset import MultiWebDataset, load_daos_config

    config = load_daos_config(dataset_config) if isinstance(dataset_config, str) else dataset_config
    group_list = _resolve_group_list(config, groups)
    datasets: dict[str, dict] = {}
    for group_name in group_list:
        for name, info in config.get("groups", {}).get(group_name, {}).get("datasets", {}).items():
            if not info.get("skip", False):
                datasets[name] = info
    if not datasets:
        return {}

    temp_mwd = MultiWebDataset(
        config=config,
        groups=group_list,
        daos_mount=dataset_root,
        weight_overrides={name: 1.0 for name in datasets},
        world_size=1,
        rank=0,
    )
    sources: dict[str, dict[str, Any]] = {}
    for name, shards in temp_mwd.get_validation_shards().items():
        if not shards:
            continue
        val_samples = None
        manifest_path = os.path.join(dataset_root, datasets[name]["path"], "manifest.json")
        try:
            with open(manifest_path) as f:
                val_samples = json.load(f).get("val_samples")
        except (OSError, ValueError):
            pass
        sources[name] = {"shards": list(shards), "val_samples": val_samples}
    return sources


def subset_stride(val_samples: int | None, num_samples: int) -> int:
    """Stride that spreads ``num_samples`` evenly over a source's val split."""
    if not val_samples or num_samples <= 0:
        return 1
    return max(1, val_samples // num_samples)


class TaskValidationDataset(torch.utils.data.IterableDataset):
    """Stream one source's time-series val shards through the training transform.

    Keeps raw sample ``i`` when ``i % stride == offset``. Shards are read in
    order (``shardshuffle=False``) and indexing restarts on each ``__iter__``,
    so every pass sees the same subset.
    """

    def __init__(self, shards, transform, offset: int = 0, stride: int = 1):
        if stride < 1 or not 0 <= offset < stride:
            raise ValueError(f"invalid offset/stride {offset}/{stride}")
        self.shards = list(shards)
        self.transform = transform
        self.offset = offset
        self.stride = stride

    def __iter__(self) -> Iterator[dict[str, Any]]:
        import webdataset as wds

        from src.data.multi_webdataset import MultiWebDataset

        keys = MultiWebDataset._MODALITY_PIPELINE["time_series"][0]
        base = wds.WebDataset(self.shards, nodesplitter=None, shardshuffle=False, empty_check=False)
        for i, sample in enumerate(base):
            if (i % self.stride) != self.offset:
                continue
            try:
                row = tuple(sample.get(k) for k in keys)
                processed = MultiWebDataset._process_time_series_sample(None, row)
                out = None if processed is None else self.transform.transform_sample(processed)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"TaskValidationDataset: skipping sample {sample.get('__key__')}: {e}")
                continue
            if out is not None:
                yield out


def build_task_validation_loader(
    shards,
    tokenizer,
    model_config,
    batch_size: int,
    max_length: int = 2048,
    max_seq_length: int = 2048,
    offset: int = 0,
    stride: int = 1,
):
    """DataLoader over one source's val shards, collated as in training."""
    from src.data.collate import MultimodalCollator
    from src.data.multi_webdataset import ModalityAwareWebDatasetWrapper
    from src.config import DYNAMIC_LENGTH_TS_PROJECTORS

    transform = ModalityAwareWebDatasetWrapper.sample_transform(
        tokenizer, "time_series", model_config=model_config, max_length=max_length
    )
    dataset = TaskValidationDataset(shards, transform, offset=offset, stride=stride)
    collator = MultimodalCollator(
        tokenizer,
        max_seq_length=None if getattr(model_config, "is_interleaved_qa", False) else max_seq_length,
        passthrough_time_series=getattr(model_config, "ts_projector", None)
        in DYNAMIC_LENGTH_TS_PROJECTORS,
    )
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, collate_fn=collator, num_workers=0
    )


def _batch_size_of(batch) -> int:
    text = batch.get("text") if isinstance(batch, dict) else None
    if isinstance(text, torch.Tensor) and text.dim() > 0:
        return int(text.shape[0])
    if isinstance(text, (list, tuple)):
        return len(text)
    return 0


def evaluate_loss(
    model,
    loader,
    device,
    max_batches: int | None = None,
    autocast_dtype: torch.dtype | None = torch.bfloat16,
) -> dict[str, Any]:
    """Mean loss of ``model`` over ``loader``.

    ``loss`` is the mean of finite per-batch training losses; non-finite
    batches are counted in ``nonfinite_batches`` and excluded. ``max_batches``
    caps batches consumed (finite or not), so the evaluated subset is fixed.
    ``components`` holds
    the model's per-component means (text weighted by supervised tokens, aux
    decoders by their counts) when the model reports ``last_loss_components``.
    The caller is responsible for ``model.eval()``.
    """
    from src.decoders.types import move_tensors
    from src.training.trainer_native import forward_training_batch

    device = torch.device(device)
    use_autocast = autocast_dtype is not None and device.type in ("cuda", "xpu")
    batch_losses: list[float] = []
    samples = 0
    consumed = 0
    nonfinite = 0
    comp_sums: dict[str, list[float]] = {}
    with torch.no_grad():
        for batch in loader:
            if max_batches is not None and consumed >= max_batches:
                break
            consumed += 1
            batch = move_tensors(batch, device)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_autocast):
                _, loss, _ = forward_training_batch(model, batch)
            if loss is None:
                continue
            value = float(loss.detach().float().item())
            if not math.isfinite(value):
                nonfinite += 1
                logger.warning(f"evaluate_loss: excluding non-finite batch loss {value}")
                continue
            batch_losses.append(value)
            samples += _batch_size_of(batch)
            components = getattr(model, "last_loss_components", None) or {}
            for name, (comp_value, count) in components.items():
                count = float(count)
                acc = comp_sums.setdefault(name, [0.0, 0.0])
                acc[0] += float(comp_value) * count
                acc[1] += count
    return {
        "loss": sum(batch_losses) / len(batch_losses) if batch_losses else None,
        "batches": len(batch_losses),
        "nonfinite_batches": nonfinite,
        "samples": samples,
        "components": {
            name: {"mean": s / c, "count": c} for name, (s, c) in comp_sums.items() if c > 0
        },
    }
