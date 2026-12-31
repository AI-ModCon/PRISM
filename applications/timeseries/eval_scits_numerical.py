#!/usr/bin/env python3
"""Evaluate joint-run SciTS forecasting and imputation on held-out shards."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from applications.timeseries.eval_scits_joint import _load_checkpoint, _sha256  # noqa: E402
from applications.timeseries.eval_task_val_loss import (  # noqa: E402
    build_model,
    default_device,
    find_run_config,
)


@lru_cache(maxsize=8)
def _source_channel_layouts(path):
    """Index source records whose input and target channel counts differ."""
    layouts = {}
    with path.open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            record = json.loads(line)
            input_ts = record.get("input_ts")
            gt_result = record.get("gt_result")
            if not isinstance(input_ts, dict) or not isinstance(gt_result, dict):
                continue
            inputs = input_ts.get("channel_detail")
            targets = gt_result.get("channel_detail")
            if isinstance(inputs, list) and isinstance(targets, list) and len(inputs) != len(targets):
                layouts[index] = (record.get("id"), input_ts.get("path"), inputs, targets)
    return layouts


def target_history_channels(metadata, target_channels):
    """Resolve target channels to history channels without using target values."""
    history_channels = metadata["history_value_channels"]
    if target_channels == history_channels:
        return tuple(range(target_channels)), None
    if metadata.get("task_type") != "forecasting":
        raise ValueError("Non-forecast target and input channel counts differ")
    source_path = Path(metadata["source"]) / metadata["metadata_path"]
    index = metadata["original_index"]
    if type(index) is not int or index < 0:
        raise ValueError("Invalid source record index")
    layout = _source_channel_layouts(source_path).get(index)
    if layout is None:
        raise ValueError(f"No source channel layout for {metadata['id']}")
    sample_id, input_path, inputs, targets = layout
    declared_targets = metadata.get("gt_result")
    if (
        sample_id != metadata["id"]
        or input_path != metadata["source_path"]
        or not isinstance(declared_targets, dict)
        or targets != declared_targets.get("channel_detail")
        or len(inputs) != history_channels
        or len(targets) != target_channels
        or any(not isinstance(name, str) or not name for name in (*inputs, *targets))
        or len(set(inputs)) != len(inputs)
        or len(set(targets)) != len(targets)
        or any(name not in inputs for name in targets)
    ):
        raise ValueError(f"Ambiguous or inconsistent source channel layout for {metadata['id']}")
    return tuple(inputs.index(name) for name in targets), source_path


def scoring_mask(target, target_valid, history, metadata, history_channels=None):
    """Keep target-valid cells; for imputation keep only missing input cells."""
    if target.ndim == 1:
        target = target.unsqueeze(-1)
    if target_valid.ndim == 1:
        target_valid = target_valid.unsqueeze(-1)
    if history.ndim == 1:
        history = history.unsqueeze(-1)
    if target.ndim != 2 or target_valid.shape != target.shape or history.ndim != 2:
        raise ValueError("Invalid numerical target, validity mask, or history shape")
    channels = metadata.get("history_value_channels")
    has_mask = metadata.get("history_has_observation_mask")
    if type(channels) is not int or channels < 1 or type(has_mask) is not bool:
        raise ValueError("Qualified numerical history layout metadata is required")
    if history.shape[1] != channels * (2 if has_mask else 1):
        raise ValueError("History does not match declared channel layout")
    if history_channels is None:
        history_channels = tuple(range(target.shape[1]))
        if target.shape[1] != channels:
            raise ValueError("Target and input channel counts differ without a mapping")
    if (
        len(history_channels) != target.shape[1]
        or len(set(history_channels)) != len(history_channels)
        or any(type(channel) is not int or not 0 <= channel < channels for channel in history_channels)
    ):
        raise ValueError("Invalid target-to-history channel mapping")
    if has_mask:
        observed_values = history[:, channels:]
        if not ((observed_values == 0) | (observed_values == 1)).all():
            raise ValueError("History observation mask must be binary")
        observed = observed_values.bool()
    else:
        observed = torch.ones_like(history[:, :channels], dtype=torch.bool)
    valid = target_valid.bool() & torch.isfinite(target)
    task = metadata["task_type"]
    if task == "imputation":
        if history_channels != tuple(range(channels)):
            raise ValueError("Imputation requires aligned input and target channels")
        if not has_mask or observed.shape != valid.shape:
            raise ValueError("Imputation requires aligned input observation and target masks")
        valid &= ~observed
    elif task != "forecasting":
        raise ValueError(f"Unknown numerical task: {task}")
    return target, valid, history[:, history_channels], observed[:, history_channels]


def score_cells(target, mask, prediction, baseline, quantiles):
    """Return additive statistics and per-cell details in original target units."""
    if prediction.ndim != 3 or prediction.shape[:2] != target.shape or prediction.shape[2] != len(quantiles):
        raise ValueError("Prediction shape does not match target and quantiles")
    if baseline.shape != target.shape or mask.shape != target.shape:
        raise ValueError("Baseline or mask shape does not match target")
    if not quantiles or any(not 0 < q < 1 for q in quantiles) or any(
        a >= b for a, b in zip(quantiles, quantiles[1:], strict=False)
    ):
        raise ValueError("Quantiles must be strictly increasing and in (0,1)")
    if not torch.isfinite(baseline[mask]).all():
        raise ValueError("Baseline must be finite for every target")
    median = min(range(len(quantiles)), key=lambda index: abs(quantiles[index] - 0.5))
    cells = []
    for h, v in mask.nonzero().tolist():
        truth, pred, base = float(target[h, v]), prediction[h, v].double(), float(baseline[h, v])
        values = pred.tolist()
        cell = {"horizon": h, "channel": v, "target": truth, "baseline": base,
                "quantiles": values if torch.isfinite(pred).all() else None}
        if cell["quantiles"] is not None:
            error = truth - pred
            levels = torch.tensor(quantiles, dtype=torch.float64)
            pinball = torch.maximum(levels * error, (levels - 1) * error)
            endpoint_pred = torch.cat((pred[:1], pred, pred[-1:]))
            endpoint_levels = torch.tensor((0.0, *quantiles, 1.0), dtype=torch.float64)
            endpoint_error = truth - endpoint_pred
            endpoint_loss = torch.maximum(endpoint_levels * endpoint_error, (endpoint_levels - 1) * endpoint_error)
            cell.update(
                absolute_error=abs(float(pred[median]) - truth),
                squared_error=(float(pred[median]) - truth) ** 2,
                pinball=pinball.tolist(),
                crps_flat_tail=float(2 * torch.trapezoid(endpoint_loss, endpoint_levels)),
                quantile_crossing=any(a > b for a, b in zip(values, values[1:], strict=False)),
            )
        cells.append(cell)
    return cells


def summarize_cells(cells, quantiles):
    valid = [cell for cell in cells if cell["quantiles"] is not None]
    n = len(cells)
    count = len(valid)
    def mean(values):
        return sum(values) / len(values) if values else None
    return {
        "eligible_cells": n, "valid_prediction_cells": count, "invalid_prediction_cells": n - count,
        "coverage": count / n if n else None,
        "mae": mean([c["absolute_error"] for c in valid]),
        "mse": mean([c["squared_error"] for c in valid]),
        "pinball": {
            str(q): mean([c["pinball"][i] for c in valid]) for i, q in enumerate(quantiles)
        },
        "crps_flat_tail": mean([c["crps_flat_tail"] for c in valid]),
        "quantile_crossing_cells": sum(c["quantile_crossing"] for c in valid),
        "baseline_mae_all": mean([abs(c["baseline"] - c["target"]) for c in cells]),
        "baseline_mae_valid": mean([abs(c["baseline"] - c["target"]) for c in valid]),
    }


def evaluate(model, tokenizer, config, shards, *, device, limit_per_task=None):
    import webdataset as wds
    from src.config import DYNAMIC_LENGTH_TS_PROJECTORS
    from src.data.collate import MultimodalCollator
    from src.data.multi_webdataset import ModalityAwareWebDatasetWrapper, MultiWebDataset
    from src.data.omnimodal_builder import _InterleavedSciTSDataset

    if not config.is_interleaved_qa or "time_series" not in model.encoders or "time_series" not in model.decoders:
        raise ValueError("Joint interleaved model requires time-series encoder and decoder")
    if limit_per_task is not None and limit_per_task < 1:
        raise ValueError("limit_per_task must be positive")
    decoder = model.decoders["time_series"]
    quantiles = tuple(decoder.quantiles)
    ts_tokens = int(model.encoders["time_series"].tokens_per_instance())
    max_length = int(config.max_merged_seq_length or 2048)
    if not 0 < ts_tokens < max_length:
        raise ValueError("Invalid time-series token reservation")
    transform = ModalityAwareWebDatasetWrapper.sample_transform(
        tokenizer, "time_series", model_config=config, max_length=max_length - ts_tokens + 1,
    )
    collator = MultimodalCollator(
        tokenizer, max_seq_length=None, passthrough_time_series=config.ts_projector in DYNAMIC_LENGTH_TS_PROJECTORS,
    )
    records, exclusions, counts, seen = [], [], {"forecasting": 0, "imputation": 0}, set()
    mapping_sources = set()
    model.eval()
    for raw in wds.WebDataset([str(path) for path in shards], nodesplitter=None,
                              shardshuffle=False, empty_check=False):
        missing = [key for key in ("meta.json", "ts.npy", "text", "gt_ts.npy", "gt_ts_mask.npy") if key not in raw]
        if missing:
            raise ValueError(f"Sample {raw.get('__key__')} missing {missing}")
        metadata = json.loads(raw["meta.json"])
        task, sample_id = metadata["task_type"], metadata["id"]
        if task not in counts or not isinstance(sample_id, str) or not sample_id:
            raise ValueError("Invalid task type or sample ID")
        identity = (metadata["task_id"], sample_id)
        if identity in seen:
            raise ValueError(f"Duplicate sample: {identity}")
        seen.add(identity)
        if limit_per_task is not None and counts[task] >= limit_per_task:
            continue
        counts[task] += 1
        if metadata.get("gt_text") not in (None, ""):
            raise ValueError(f"Numerical sample has a text target; prompt safety requires review: {identity}")
        processed = MultiWebDataset._process_time_series_sample(
            None, (raw["ts.npy"], raw["text"], metadata, raw["gt_ts.npy"], raw["gt_ts_mask.npy"]),
        )
        sample = transform.transform_sample(processed)
        if sample is None:
            raise ValueError(f"Training transform rejected {identity}")
        raw_target = sample["time_series_target"]
        target_width = 1 if raw_target.ndim == 1 else raw_target.shape[1]
        history_channels, mapping_source = target_history_channels(metadata, target_width)
        if mapping_source is not None:
            mapping_sources.add(mapping_source)
        target, mask, history, observed = scoring_mask(
            raw_target, sample["time_series_target_mask"], sample["time_series"], metadata, history_channels,
        )
        if target.shape[0] > decoder.horizon or target.shape[1] > decoder.num_vars:
            raise ValueError(f"Target shape exceeds decoder capacity: {identity}")
        markers = tuple(config.modality_start_end_token_indices["time_series"])
        adapted = list(_InterleavedSciTSDataset([sample], markers, text_budget=max_length - ts_tokens))
        if not adapted:
            exclusions.append({"task": task, "task_id": identity[0], "id": sample_id,
                               "reason": "training_text_budget"})
            continue
        batch = collator(adapted)
        for key in ("text_labels", "time_series_target", "time_series_target_mask"):
            batch.pop(key, None)
        batch = {
            key: value.to(device) if torch.is_tensor(value) else
            [v.to(device) if torch.is_tensor(v) else v for v in value] if isinstance(value, list) else value
            for key, value in batch.items()
        }
        with torch.no_grad(), torch.autocast(
            device_type=torch.device(device).type, dtype=torch.bfloat16,
            enabled=torch.device(device).type in ("cuda", "xpu"),
        ):
            prediction = model.forward_outputs(batch, requested_outputs=["time_series"]).predictions["time_series"]
        if prediction.ndim != 4 or prediction.shape[0] != 1:
            raise ValueError(f"Unexpected numerical prediction shape: {tuple(prediction.shape)}")
        prediction = prediction[0, :target.shape[0], :target.shape[1], :].detach().cpu()
        if task == "imputation":
            baseline_values = sample["time_series_history_mean"]
        else:
            baseline_values = torch.empty(history.shape[1])
            for channel in range(history.shape[1]):
                indices = observed[:, channel].nonzero().flatten()
                if not len(indices):
                    raise ValueError(f"No observed input for forecasting baseline: {identity}")
                baseline_values[channel] = history[indices[-1], channel]
        baseline = baseline_values.unsqueeze(0).expand_as(target)
        cells = score_cells(target, mask, prediction, baseline, quantiles)
        records.append({"task": task, "task_id": identity[0], "id": sample_id,
                        "target_history_channels": history_channels,
                        "decoder_statistics_history_channels": tuple(range(target.shape[1])),
                        "metrics": summarize_cells(cells, quantiles), "cells": cells})
    if not seen:
        raise ValueError("Validation shards contain no samples")
    tasks = {}
    for task in counts:
        cells = [cell for record in records if record["task"] == task for cell in record["cells"]]
        horizons, channels, datasets = defaultdict(list), defaultdict(list), defaultdict(list)
        for cell in cells:
            horizons[cell["horizon"]].append(cell)
            channels[cell["channel"]].append(cell)
        for record in records:
            if record["task"] == task:
                datasets[record["task_id"]].extend(record["cells"])
        tasks[task] = {
            "samples_selected": counts[task],
            "samples_evaluated": sum(record["task"] == task for record in records),
            "baseline": "last_observed" if task == "forecasting" else "observed_history_mean",
            "metrics": summarize_cells(cells, quantiles),
            "by_horizon": {str(h): summarize_cells(group, quantiles) for h, group in sorted(horizons.items())},
            "by_channel": {str(v): summarize_cells(group, quantiles) for v, group in sorted(channels.items())},
            "by_dataset": {name: summarize_cells(group, quantiles) for name, group in sorted(datasets.items())},
        }
    return {"tasks": tasks, "records": records, "exclusions": exclusions, "quantiles": quantiles,
            "channel_mapping_sources": [
                {"path": str(path), "sha256": _sha256(path)} for path in sorted(mapping_sources)
            ],
            "complete": limit_per_task is None,
            "limit_per_task": limit_per_task,
            "crps_definition": "2 * trapezoidal pinball integral with constant predicted quantiles in the tails"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--val-shards", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-per-task", type=int)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = (args.config or find_run_config(args.checkpoint)).resolve()
    checkpoint = args.checkpoint.resolve()
    shards = sorted(args.val_shards.resolve().glob("*.tar"))
    if not shards:
        raise FileNotFoundError(f"No validation shards under {args.val_shards}")
    model, tokenizer, model_config = build_model(config)
    step = _load_checkpoint(model, checkpoint, config)
    device = args.device or default_device()
    model.to(device)
    result = evaluate(model, tokenizer, model_config, shards, device=device, limit_per_task=args.limit_per_task)
    result["provenance"] = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": _sha256(checkpoint / "model.safetensors"),
        "checkpoint_step": step, "config": str(config), "config_sha256": _sha256(config),
        "shards": [{"path": str(path), "sha256": _sha256(path)} for path in shards],
        "device": device, "torch_version": torch.__version__,
    }
    with args.output.open("x", encoding="utf-8") as writer:
        json.dump(result, writer, indent=2, allow_nan=False)
        writer.write("\n")


if __name__ == "__main__":
    main()
