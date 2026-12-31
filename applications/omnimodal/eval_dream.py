"""Evaluate DREAM expression checkpoints on the staged validation or test split.

Use the run's saved Hydra config; the prediction path and data collator are
the same as training. Results include per-record predictions in target units.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import torch
from src.data.omnimodal_builder import DreamExpressionDataset, _collate_dream_batch
from src.decoders.regression import regression_metrics
from torch.utils.data import DataLoader


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_split(path: Path) -> dict:
    """Fingerprint and validate the exact rows consumed by DreamExpressionDataset."""
    digest = hashlib.sha256()
    count = 0
    mean = 0.0
    with path.open("rb") as stream:
        for line_no, raw in enumerate(stream, 1):
            digest.update(raw)
            line = raw.decode("utf-8").strip()
            parts = line.split("\t")
            if not line or len(parts) < 2 or not parts[0]:
                raise ValueError(f"{path}:{line_no}: invalid DREAM record")
            value = float(parts[1])
            if not math.isfinite(value):
                raise ValueError(f"{path}:{line_no}: nonfinite target")
            count += 1
            mean += (value - mean) / count
    if not count:
        raise ValueError(f"{path}: empty split")
    return {"path": str(path.resolve()), "sha256": digest.hexdigest(), "count": count, "target_mean": mean}


def evaluate(model, dataset, *, device: torch.device, batch_size: int, baseline: float,
             limit: int | None, use_autocast: bool = True, score_mse: bool = True,
             target_scale: float = 1.0, target_offset: float = 0.0):
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("batch_size and limit must be positive")
    if not math.isfinite(baseline):
        raise ValueError("baseline must be finite")
    if not math.isfinite(target_scale) or target_scale <= 0 or not math.isfinite(target_offset):
        raise ValueError("target_scale must be positive and finite; target_offset must be finite")
    samples = itertools.islice(dataset, limit) if limit is not None else iter(dataset)
    loader = DataLoader(_IterableSamples(samples), batch_size=batch_size, collate_fn=_collate_dream_batch)
    records = []
    model.eval()
    for batch in loader:
        targets = batch.pop("dna_expression_target").reshape(-1).double()
        batch["text"] = batch["text"].to(device)
        batch["dna"] = {
            name: tuple(t.to(device) for t in values)
            for name, values in batch["dna"].items()
        }
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16,
            enabled=use_autocast and device.type != "cpu",
        ):
            prediction = model.predict(batch, requested_outputs=["dna_expression"]).predictions["dna_expression"]
        if prediction.shape != (len(targets), 1):
            raise ValueError(f"Unexpected prediction shape: {tuple(prediction.shape)}")
        for raw_target, pred in zip(targets.tolist(), prediction.detach().cpu().double().flatten().tolist(), strict=True):
            target = raw_target * target_scale + target_offset
            if not math.isfinite(target):
                raise ValueError("Nonfinite target from DREAM dataset")
            records.append({
                "sample_index": len(records), "raw_target": raw_target, "target": target,
                "prediction": pred if math.isfinite(pred) else None,
            })
    if not records:
        raise ValueError("Evaluation split produced no samples")
    valid = [row for row in records if row["prediction"] is not None]
    metrics = None
    if valid:
        pred = torch.tensor([r["prediction"] for r in valid], dtype=torch.float64)
        target = torch.tensor([r["target"] for r in valid], dtype=torch.float64)
        metrics = regression_metrics(pred, target)
        if not score_mse:
            metrics["mse"] = None
        if not math.isfinite(metrics["pearson_r"]):
            metrics["pearson_r"] = None
        valid_baseline_mse = (target - baseline).square().mean().item() if score_mse else None
    else:
        valid_baseline_mse = None
    all_targets = torch.tensor([r["target"] for r in records], dtype=torch.float64)
    baseline_mse = (all_targets - baseline).square().mean().item() if score_mse else None
    return {
        "count": len(records), "valid_predictions": len(valid),
        "invalid_predictions": len(records) - len(valid),
        "coverage": len(valid) / len(records), "metrics": metrics,
        "train_mean_baseline": {
            "prediction": baseline, "mse": baseline_mse,
            "mse_on_valid_predictions": valid_baseline_mse, "pearson_r": None,
        },
        "records": records,
    }


class _IterableSamples(torch.utils.data.IterableDataset):
    def __init__(self, samples):
        self.samples = samples

    def __iter__(self):
        return iter(self.samples)


def load_model(checkpoint: Path, config_path: Path, device: torch.device, *, route: str = "dna"):
    from omegaconf import OmegaConf
    from safetensors import safe_open
    from src.model import UnifiedTransformer
    from src.train import build_model_config, build_training_config
    from src.training.distributed import load_model_weights_only
    from src.utils.lora_utils import apply_lora_torchtune

    if route not in ("dna", "crystal", "crystal_edit"):
        raise ValueError(f"Unsupported evaluation route: {route}")
    cfg = OmegaConf.load(config_path)
    model = UnifiedTransformer(build_model_config(cfg))
    if route == "crystal_edit":
        if "crystal" not in model.decoders:
            raise ValueError("Model configuration lacks crystal decoder")
        model.decoders["crystal"].backend.ensure_loaded()
    if cfg.training.get("lora_enabled", False):
        tc = build_training_config(cfg, model.config, output_dir=str(checkpoint), seed=0)
        model.backbone = apply_lora_torchtune(
            model.backbone, rank=tc.lora_r, alpha=tc.lora_alpha,
            dropout=tc.lora_dropout, target_modules=tc.lora_target_modules,
        )
    weights = checkpoint / "model.safetensors"
    with safe_open(str(weights), framework="pt", device="cpu") as stream:
        saved = {k.removeprefix("module."): tuple(stream.get_slice(k).get_shape()) for k in stream.keys()}
    if route == "dna":
        prefixes = ("backbone.", "encoders.dna.", "projectors.dna.", "decoders.dna_expression.")
    elif route == "crystal_edit":
        prefixes = ("backbone.", "projectors.crystal.", "decoders.crystal.backend._diffusion_module.")
    else:
        prefixes = ("backbone.", "projectors.crystal.")
    required = {
        key: tuple(parameter.shape) for key, parameter in model.named_parameters()
        if key.startswith(prefixes)
    }
    for prefix in prefixes:
        if not any(k.startswith(prefix) for k in required):
            raise ValueError(f"Model configuration lacks required parameters: {prefix}")
    missing = required.keys() - saved.keys()
    unexpected_lora = {k for k in saved if k.startswith("backbone.") and ".lora_" in k} - required.keys()
    shape_mismatch = {
        key: (required[key], saved[key]) for key in required.keys() & saved.keys()
        if required[key] != saved[key]
    }
    if missing or unexpected_lora or shape_mismatch:
        raise ValueError(
            f"Checkpoint/config mismatch: missing={sorted(missing)}, "
            f"unexpected LoRA={sorted(unexpected_lora)}, shape mismatch={shape_mismatch}"
        )
    load_model_weights_only(model, str(checkpoint), device="cpu")
    model.to(device)
    if device.type != "cpu":
        model.backbone.to(torch.bfloat16)
    model.eval()
    return model, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="Saved run .hydra/config.yaml")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-autocast", action="store_true",
                        help="Disable mixed-precision autocast; the accelerator backbone remains bfloat16")
    parser.add_argument("--test-target-scale", type=float, help="Positive external test-to-training affine scale")
    parser.add_argument("--test-target-offset", type=float, help="External test-to-training affine offset")
    parser.add_argument("--test-target-transform-source", help="Provenance for the externally established transform")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")
    transform = (args.test_target_scale, args.test_target_offset, args.test_target_transform_source)
    if any(value is not None for value in transform):
        if args.split != "test" or any(value is None for value in transform) or not args.test_target_transform_source.strip():
            parser.error("Test target scale, offset, and nonempty source must be supplied together for --split test")
        if not math.isfinite(args.test_target_scale) or args.test_target_scale <= 0 or not math.isfinite(args.test_target_offset):
            parser.error("Test target scale must be positive and finite and offset must be finite")
    from transformers import AutoTokenizer

    device = torch.device(args.device)
    train = scan_split(args.data / "train.txt")
    split_file = "val.txt" if args.split == "val" else "filtered_test_data_with_MAUDE_expression.txt"
    heldout = scan_split(args.data / split_file)
    checkpoint_hash = sha256_file(args.checkpoint / "model.safetensors")
    config_hash = sha256_file(args.config)
    model, _ = load_model(args.checkpoint, args.config, device)
    decoder = model.decoders["dna_expression"]
    dna_tokenizer = AutoTokenizer.from_pretrained(
        model.config.dna_model_name, local_files_only=True,
    )
    dataset = DreamExpressionDataset(
        args.data, model.backbone_tokenizer, dna_tokenizer,
        dna_ref_tokens=tuple(model.config.modality_start_end_token_indices["dna_reference"]),
        max_dna_length=int(model.config.max_dna_length or 64),
        rank=0, world_size=1, split=args.split,
    )
    results = evaluate(model, dataset, device=device, batch_size=args.batch_size,
                       baseline=train["target_mean"], limit=args.limit, use_autocast=not args.no_autocast,
                       score_mse=args.split != "test" or args.test_target_scale is not None,
                       target_scale=args.test_target_scale if args.test_target_scale is not None else 1.0,
                       target_offset=args.test_target_offset if args.test_target_offset is not None else 0.0)
    expected = min(heldout["count"], args.limit) if args.limit is not None else heldout["count"]
    if results["count"] != expected:
        raise ValueError(f"Expected {expected} examples; evaluated {results['count']}")
    results.update({
        "split": args.split, "complete": results["count"] == heldout["count"],
        "device": str(device), "batch_size": args.batch_size,
        "autocast_dtype": "bfloat16" if device.type != "cpu" and not args.no_autocast else None,
        "backbone_parameter_dtypes": sorted({
            str(parameter.dtype).removeprefix("torch.") for parameter in model.backbone.parameters()
        }),
        "train": train, "heldout": heldout,
        "checkpoint": str(args.checkpoint.resolve()), "config": str(args.config.resolve()),
        "checkpoint_sha256": checkpoint_hash, "config_sha256": config_hash,
        "target_standardization": {"mean": decoder.target_mean, "std": decoder.target_std},
        "test_target_scale_warning": args.split == "test" and args.test_target_scale is None,
        "target_scale_protocol": {
            "status": "external_affine" if args.test_target_scale is not None else
                      "unresolved" if args.split == "test" else "training_units",
            "scale": args.test_target_scale, "offset": args.test_target_offset,
            "source": args.test_target_transform_source,
        },
    })
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
