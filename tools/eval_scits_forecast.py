#!/usr/bin/env python3
"""Score a SciTS forecast checkpoint on held-out val_shards.

Command-line version of section 4 of
applications/timeseries/olmo_scits_forecast.ipynb (the only numeric forecast
evaluator so far; tools/universal_evaluator.py scores SciTS *text* answers).
The model loading, data path and metrics are the same:

  1. build the model from a forecast preset and load the checkpoint's
     model.safetensors;
  2. stream <data-dir>/val_shards with the training loader;
  3. capture the forecast head's de-normalized quantiles
     (horizon x channels x quantiles);
  4. score valid target cells: mae, rmse, smae (MAE / history scale),
     smae_mean / smae_last (history-mean and last-value baselines), pinball,
     coverage80, and skill_vs_last = 1 - smae / smae_last.

Example (inside the PRISM Kestrel image, on a GPU node):

    python3 tools/eval_scits_forecast.py \\
        --checkpoint outputs/<run>/checkpoints/step_500 \\
        --model-preset src/conf/model/prism_olmo1b_intern_s2_397b_ts_forecast.yaml \\
        --data-dir "$PRISM_DATA_ROOT/SciTS-forecast-full" \\
        --n-eval 500 --max-per-task 50 --out-dir outputs/<run>/eval/step_500

Writes summary.json (overall + per-task), samples.csv and forecasts.png to
--out-dir. Start with skill_vs_last (> 0 beats persistence) and coverage80
(about 0.8 when the 0.1-0.9 band is calibrated).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

METRICS = ["mae", "rmse", "smae", "smae_mean", "smae_last", "pinball", "coverage80"]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True, type=Path,
                   help="Checkpoint directory containing model.safetensors (e.g. .../step_500)")
    p.add_argument("--model-preset", required=True, type=Path,
                   help="Model preset YAML used for training (src/conf/model/...)")
    p.add_argument("--data-dir", required=True, type=Path,
                   help="Converted SciTS directory with val_shards/")
    p.add_argument("--n-eval", type=int, default=200, help="Max samples to score (0 = all)")
    p.add_argument("--max-per-task", type=int, default=20, help="Max samples per SciTS task (0 = no cap)")
    p.add_argument("--n-plot", type=int, default=6)
    p.add_argument("--device", default="cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES", "x") != "" else "cpu")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--save-predictions", action="store_true",
                   help="Also write predictions.npz (per-sample quantiles), e.g. to compare "
                        "two software stacks on the same checkpoint and samples")
    return p.parse_args()


def _last_observed(history, num_vars, fallback):
    """Last observed value per channel; history may carry an appended observation mask."""
    import torch

    history = history[:, None] if history.dim() == 1 else history
    values = history[:, :num_vars]
    observed = torch.isfinite(values)
    if history.shape[1] == 2 * num_vars:
        observed &= history[:, num_vars:].bool()
    out = fallback.clone()
    for channel in range(num_vars):
        idx = observed[:, channel].nonzero()
        if len(idx):
            out[channel] = values[idx[-1, 0], channel]
    return out


def _align_backbone_vocab(model, state_dict):
    """Resize the backbone embeddings to the checkpoint's vocab if they differ.

    Training grows the embedding table to the tokenizer length (src/model.py).
    Rebuilding from the same preset normally reproduces it, so this is usually
    a no-op. It replaces tools.universal_evaluator._align_checkpoint_backbone_vocab,
    whose module pulls in the text-eval stack (nltk) that the SciTS image omits.
    """
    import torch

    backbone = getattr(model, "backbone", None)
    if backbone is None:
        return state_dict
    weight = backbone.get_input_embeddings().weight
    key = next((k for k, p in model.named_parameters() if p is weight), None)
    if key is None or key not in state_dict:
        return state_dict
    target, current = int(state_dict[key].shape[0]), int(weight.shape[0])
    if target != current:
        print(f"resizing backbone embeddings {current} -> {target} to match checkpoint", flush=True)
        rng = torch.get_rng_state()
        try:
            torch.manual_seed(0)
            backbone.resize_token_embeddings(target)
        finally:
            torch.set_rng_state(rng)
    return state_dict


def main() -> None:
    args = _parse_args()
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from transformers.utils import logging as hf_logging

    from src.config import ModelConfig
    from src.data.collate import MultimodalCollator
    from src.data.multi_webdataset import ModalityAwareWebDatasetWrapper
    from src.decoders import remap_legacy_decoder_keys
    from src.model import UnifiedTransformer

    hf_logging.disable_progress_bar()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load the model (notebook cell 21) ---
    preset = OmegaConf.to_container(OmegaConf.load(args.model_preset), resolve=True)
    preset["llm_backbone_id"] = preset.pop("backbone_id")
    preset["llm_tokenizer_id"] = preset.pop("tokenizer_id")
    model_config = ModelConfig(**preset)
    model = UnifiedTransformer(model_config)
    state_dict = {
        k.removeprefix("module."): v
        for k, v in load_file(str(args.checkpoint / "model.safetensors")).items()
    }
    state_dict = remap_legacy_decoder_keys(_align_backbone_vocab(model, state_dict))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"loaded {len(state_dict)} tensors from {args.checkpoint}; "
          f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if missing:
        print("  missing (first 10):", missing[:10], flush=True)
    model = model.to(args.device).eval()
    tokenizer = model.backbone_tokenizer

    decoder = model.decoders["time_series"]
    horizon, num_vars = decoder.horizon, decoder.num_vars
    quantiles = list(decoder.quantiles)
    median_idx = decoder._median_idx

    # --- Held-out data (notebook cell 23) ---
    val_dataset = ModalityAwareWebDatasetWrapper(
        tokenizer=tokenizer,
        modalities=["time_series"],
        local_shards_dir=str(args.data_dir / "val_shards"),
        max_length=2048,
        model_config=model_config,
        resampled=False,
        shuffle_buffer=1,
    )
    collator = MultimodalCollator(tokenizer, passthrough_time_series=True)

    # --- Forecast and score (notebook cell 25) ---
    captured: dict = {}
    hook = decoder.register_forward_hook(
        lambda module, a, output: captured.__setitem__("quantiles", output[0].detach().float().cpu())
    )
    records, examples, skipped, task_counts = [], [], Counter(), Counter()
    predictions: dict = {}
    levels = torch.tensor(quantiles)
    try:
        with torch.inference_mode():
            for sample in val_dataset:
                if args.n_eval and len(records) >= args.n_eval:
                    break
                if sample.get("time_series_target") is None:
                    skipped["no numeric target"] += 1
                    continue
                task_id = sample.get("task_id", "unknown")
                if args.max_per_task and task_counts[task_id] >= args.max_per_task:
                    skipped["task already has max_per_task samples"] += 1
                    continue
                target = sample["time_series_target"].float()
                target = target[:, None] if target.dim() == 1 else target
                H, V = target.shape
                if H > horizon or V > num_vars:
                    skipped["target larger than head"] += 1
                    continue
                mask = sample["time_series_target_mask"].reshape(H, V) & torch.isfinite(target)
                if not mask.any():
                    skipped["no valid target cells"] += 1
                    continue

                batch = {
                    k: v.to(args.device) if isinstance(v, torch.Tensor)
                    else [x.to(args.device) for x in v]
                    if isinstance(v, list) and v and isinstance(v[0], torch.Tensor)
                    else v
                    for k, v in collator([sample]).items()
                }
                captured.clear()
                try:
                    model(batch, labels=batch["text"])
                except RuntimeError as exc:
                    skipped["forward error"] += 1
                    print(f"skip {sample['_metadata']}: {exc}", flush=True)
                    continue

                q = captured["quantiles"][0, :H, :V]
                task_counts[task_id] += 1
                if args.save_predictions:
                    predictions[str(sample["_metadata"])] = q.numpy()
                mean = sample["time_series_history_mean"][:V].float()
                scale = sample["time_series_history_scale"][:V].float()
                history = torch.as_tensor(sample["time_series"]).float()
                last = _last_observed(history, V, mean)

                y = target[mask]
                scale_m = scale.expand(H, V)[mask]
                median = q[..., median_idx][mask]
                scaled_err = (y[:, None] - q[mask]) / scale_m[:, None]
                records.append({
                    "key": sample["_metadata"],
                    "task_id": task_id,
                    "history_len": history.shape[0],
                    "horizon": H,
                    "variates": V,
                    "valid_cells": int(mask.sum()),
                    "mae": (median - y).abs().mean().item(),
                    "rmse": (median - y).pow(2).mean().sqrt().item(),
                    "smae": ((median - y).abs() / scale_m).mean().item(),
                    "smae_mean": ((mean.expand(H, V)[mask] - y).abs() / scale_m).mean().item(),
                    "smae_last": ((last.expand(H, V)[mask] - y).abs() / scale_m).mean().item(),
                    "pinball": torch.maximum(levels * scaled_err, (levels - 1) * scaled_err).mean().item(),
                    "coverage80": ((y >= q[..., 0][mask]) & (y <= q[..., -1][mask])).float().mean().item(),
                })
                if len(examples) < args.n_plot:
                    values = history[:, None] if history.dim() == 1 else history
                    examples.append({
                        "key": str(sample["_metadata"]),
                        "task_id": task_id,
                        "history": values[-max(3 * H, 64):, :V].numpy(),
                        "target": torch.where(mask, target, torch.nan).numpy(),
                        "quantiles": q.numpy(),
                    })
                if len(records) % 25 == 0:
                    print(f"{len(records)} samples scored", flush=True)
    finally:
        hook.remove()

    print(f"scored {len(records)} samples; skipped {dict(skipped)}", flush=True)
    if not records:
        raise SystemExit("no samples scored")

    # --- Results (notebook cell 27) ---
    import pandas as pd

    results = pd.DataFrame(records)
    results.to_csv(args.out_dir / "samples.csv", index=False)
    overall = results[METRICS].mean().to_dict()
    overall["skill_vs_last"] = 1 - overall["smae"] / overall["smae_last"]
    overall["n"] = len(results)
    per_task = results.groupby("task_id").agg(
        n=("key", "size"), horizon=("horizon", "median"), variates=("variates", "median"),
        **{m: (m, "mean") for m in ["smae", "smae_mean", "smae_last", "pinball", "coverage80"]},
    )
    per_task["skill_vs_last"] = 1 - per_task["smae"] / per_task["smae_last"]
    summary = {
        "checkpoint": str(args.checkpoint),
        "model_preset": str(args.model_preset),
        "data_dir": str(args.data_dir),
        "overall": overall,
        "per_task": per_task.reset_index().to_dict(orient="records"),
        "skipped": dict(skipped),
    }
    if args.save_predictions:
        import numpy as np

        np.savez_compressed(args.out_dir / "predictions.npz", **predictions)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    pd.set_option("display.width", 200)
    print("\n=== overall ===")
    print(pd.DataFrame([overall]).round(4).to_string(index=False))
    print("\n=== per task ===")
    print(per_task.sort_values("n", ascending=False).round(4).to_string())

    # --- Example forecasts (notebook cell 29) ---
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(examples), 1, figsize=(11, 2.8 * len(examples)), squeeze=False)
    for ax, ex in zip(axes[:, 0], examples):
        hist, tgt, q = ex["history"], ex["target"], ex["quantiles"]
        t_hist = range(-len(hist), 0)
        t_fut = range(0, len(tgt))
        ax.plot(t_hist, hist[:, 0], color="0.4", lw=0.8, label="history (ch 0)")
        ax.plot(t_fut, tgt[:, 0], color="k", lw=0.9, label="target")
        ax.plot(t_fut, q[:, 0, median_idx], color="tab:blue", lw=0.9, label="median")
        ax.fill_between(t_fut, q[:, 0, 0], q[:, 0, -1], color="tab:blue", alpha=0.2, label="0.1-0.9")
        ax.set_title(f"{ex['task_id']}  {ex['key']}", fontsize=8)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out_dir / "forecasts.png", dpi=110)
    print(f"\nwrote {args.out_dir}/summary.json, samples.csv, forecasts.png")


if __name__ == "__main__":
    main()
