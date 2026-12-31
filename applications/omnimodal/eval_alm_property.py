"""Evaluate one LLM4Mat property on an official held-out split.

Property units are supplied explicitly and must be verified against the source
dataset. This evaluator does not establish structural train/evaluation isolation.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch

from applications.omnimodal.eval_dream import load_model, sha256_file
from src.data.alm_cached_shard import iter_cached_shard
from src.data.alm_dataset import _LLM4MAT_PROPERTIES, _finite_property, _iter_source_shard
from src.data.alm_tasks import format_alm_property
from src.data.omnimodal_builder import _require_cached_shards


def source_name(dataset: str, split: str) -> str:
    if dataset not in _LLM4MAT_PROPERTIES or split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown LLM4Mat dataset or split: {dataset}, {split}")
    return f"LLM4Mat-Bench/data/{dataset}/{split}.csv"


def property_prompt(tokenizer, property_name: str, crystal, *, max_atoms: int, max_length: int, max_new_tokens: int):
    # Derive the exact prompt from the training formatter without exposing the target.
    sample = format_alm_property(
        {property_name: 0.0}, property_name, crystal, tokenizer,
        max_crystal_atoms=max_atoms, max_merged_length=2**31 - 1,
    )
    supervised = torch.nonzero(sample["text_labels"] != -100, as_tuple=False).flatten()
    if not len(supervised):
        raise ValueError("Property formatter produced no assistant target")
    prompt = sample["text"][:int(supervised[0])]
    merged_length = len(prompt) - 2 + min(len(crystal), max_atoms)
    if merged_length + max_new_tokens > max_length:
        return None
    return prompt


def parse_prediction(text: str, property_name: str) -> float | None:
    def reject_constant(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        parsed = json.loads(text.strip(), parse_constant=reject_constant, object_pairs_hook=unique_object)
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict) or set(parsed) != {property_name}:
        return None
    value = parsed[property_name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def metrics(records: list[dict], baseline: float) -> dict:
    eligible = [r for r in records if r["target"] is not None]
    valid = [r for r in eligible if r["prediction"] is not None]
    if not eligible:
        raise ValueError("No finite held-out property targets")
    targets = torch.tensor([r["target"] for r in eligible], dtype=torch.float64)
    mean = targets.mean()
    mad = (targets - mean).abs().mean().item()
    result = {
        "records": len(records), "eligible_targets": len(eligible),
        "status_counts": dict(sorted(Counter(r["status"] for r in records).items())),
        "token_limit_reached": sum(r.get("token_limit_reached") is True for r in records),
        "valid_predictions": len(valid), "coverage": len(valid) / len(eligible),
        "invalid_predictions": len(eligible) - len(valid),
        "target_mean": mean.item(), "target_mad_about_mean": mad,
        "target_mad_on_valid_predictions": None,
        "baseline_train_mean": baseline,
        "baseline_mae": (targets - baseline).abs().mean().item(),
        "mae": None, "rmse": None, "mad_over_mae": None,
        "baseline_mae_on_valid_predictions": None,
    }
    if valid:
        target = torch.tensor([r["target"] for r in valid], dtype=torch.float64)
        prediction = torch.tensor([r["prediction"] for r in valid], dtype=torch.float64)
        errors = (prediction - target).abs()
        mae = errors.mean().item()
        valid_mad = (target - target.mean()).abs().mean().item()
        result.update(
            mae=mae, rmse=errors.square().mean().sqrt().item(),
            target_mad_on_valid_predictions=valid_mad,
            mad_over_mae=valid_mad / mae if mae else None,
            baseline_mae_on_valid_predictions=(target - baseline).abs().mean().item(),
        )
    return result


def train_baseline(shards: list[Path], dataset: str, property_name: str) -> tuple[dict, list[dict]]:
    source = source_name(dataset, "train")
    total = 0.0
    count = invalid = 0
    fingerprints = []
    for path in shards:
        fingerprints.append({"shard": path.name, "sha256": sha256_file(path)})
        for _, sample, _ in _iter_source_shard(path):
            if sample.get("source") != source:
                continue
            value = sample["record"].get(property_name)
            if not _finite_property(value):
                invalid += 1
                continue
            count += 1
            total += (float(value) - total) / count
    if not count:
        raise ValueError(f"No finite training values for {source}: {property_name}")
    return {"count": count, "invalid_targets": invalid, "mean": total}, fingerprints


def evaluate(model, pairs, *, dataset, split, property_name, checkpoint_sha256, max_new_tokens, device, limit,
             released=False):
    if max_new_tokens < 1 or (limit is not None and limit < 1):
        raise ValueError("max_new_tokens and limit must be positive")
    tokenizer = model.tokenizer if released else model.backbone_tokenizer
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if end_id is None or tokenizer.convert_ids_to_tokens(end_id) != "<|im_end|>":
        raise ValueError("Tokenizer lacks the ChatML end token")
    stop_ids = list(dict.fromkeys(i for i in (end_id, tokenizer.eos_token_id) if i is not None))
    expected_source = source_name(dataset, split)
    records = []
    incomplete = False
    for shard, cache in pairs:
        manifest = json.loads((cache / "manifest.json").read_text())
        excluded = {entry["key"]: entry["reason"] for entry in manifest.get("excluded", [])}
        excluded_records = {
            key: sample for key, sample, _ in _iter_source_shard(shard)
            if key in excluded and sample.get("source") == expected_source
        } if excluded else {}
        samples = iter_cached_shard(
            shard, cache, structure_field="cif_structure", checkpoint_sha256=checkpoint_sha256,
        )
        for key, sample, crystal in samples:
            if sample.get("source") != expected_source:
                continue
            if limit is not None and len(records) >= limit:
                incomplete = True
                break
            value = sample["record"].get(property_name)
            row = {
                "shard": shard.name, "key": key, "source": sample["source"],
                "source_index": sample.get("source_index"), "target": None,
                "prediction": None, "output": None, "status": None,
                "generated_tokens": None, "stop_token": None, "token_limit_reached": None,
            }
            if not _finite_property(value):
                row["status"] = "invalid_target"
            else:
                row["target"] = float(value)
                if released:
                    output = model.predict_property(property_name, crystal, max_new_tokens)
                    if output is None:
                        row["status"] = "overlength"
                    else:
                        row.update(output)
                        row["prediction"] = parse_prediction(row["output"], property_name)
                        row["status"] = "ok" if row["prediction"] is not None else "invalid_output"
                else:
                    prompt = property_prompt(
                        tokenizer, property_name, crystal,
                        max_atoms=model.config.max_crystal_atoms, max_length=model.config.max_merged_seq_length,
                        max_new_tokens=max_new_tokens,
                    )
                    if prompt is None:
                        row["status"] = "overlength"
                        records.append(row)
                        continue
                    inputs = {
                        "text": prompt.unsqueeze(0).to(device),
                        "text_attention_mask": torch.ones(1, len(prompt), dtype=torch.long, device=device),
                        "crystal": [crystal.to(device)],
                    }
                    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type != "cpu"):
                        result = model.predict(
                            inputs, requested_outputs=["text"],
                            decoder_kwargs={"text": {
                                "max_new_tokens": max_new_tokens, "do_sample": False,
                                "eos_token_id": stop_ids, "pad_token_id": tokenizer.pad_token_id,
                            }},
                        )
                    generated = result.predictions["text"][0].tolist()
                    row["generated_tokens"] = len(generated)
                    stop_at = next((i for i, token in enumerate(generated) if token in stop_ids), None)
                    row["stop_token"] = generated[stop_at] if stop_at is not None else None
                    row["token_limit_reached"] = stop_at is None and len(generated) >= max_new_tokens
                    continuation = generated if stop_at is None else generated[:stop_at]
                    row["output"] = tokenizer.decode(continuation, skip_special_tokens=True)
                    row["prediction"] = parse_prediction(row["output"], property_name)
                    row["status"] = "ok" if row["prediction"] is not None else "invalid_output"
            records.append(row)
        if incomplete:
            break
        for key, sample in excluded_records.items():
            if limit is not None and len(records) >= limit:
                incomplete = True
                break
            value = sample["record"].get(property_name)
            records.append({
                "shard": shard.name, "key": key, "source": sample["source"],
                "source_index": sample.get("source_index"),
                "target": float(value) if _finite_property(value) else None,
                "prediction": None, "output": None, "status": "cache_excluded",
                "generated_tokens": None, "stop_token": None, "token_limit_reached": None,
                "reason": excluded[key],
            })
        if incomplete:
            break
    return records, not incomplete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-format", choices=("prism", "released-alm"), default="prism")
    parser.add_argument("--orb-checkpoint-sha256", help="Orb feature checkpoint SHA-256 for released ALM")
    parser.add_argument("--source-root", type=Path, required=True, help="understanding/describe directory")
    parser.add_argument("--cache-root", type=Path, required=True, help="matching Orb understanding/describe directory")
    parser.add_argument("--dataset", choices=sorted(_LLM4MAT_PROPERTIES), required=True)
    parser.add_argument("--property", dest="property_name", required=True)
    parser.add_argument("--unit", required=True, help="Declared source unit; must be independently verified")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.model_format == "prism" and args.config is None:
        parser.error("--config is required for PRISM checkpoints")
    if args.model_format == "released-alm" and (args.config is not None or not args.orb_checkpoint_sha256):
        parser.error("released ALM requires --orb-checkpoint-sha256 and does not use --config")
    if args.property_name not in _LLM4MAT_PROPERTIES[args.dataset]:
        parser.error("property is not configured for this LLM4Mat dataset")
    if not args.unit.strip() or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("unit must be nonempty and limits must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    train_shards = sorted((args.source_root / "train").glob("shard-*.tar"))
    if not train_shards:
        raise FileNotFoundError("No LLM4Mat training shards")
    manifest_path = args.source_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != "alm-source-records-v1" or manifest.get("complete") is not True:
        raise ValueError(f"Invalid source manifest: {manifest_path}")
    expected_train = manifest["splits"]["train"]["sources"][source_name(args.dataset, "train")]
    expected_heldout = manifest["splits"][args.split]["sources"][source_name(args.dataset, args.split)]
    pairs = _require_cached_shards(args.source_root / args.split, args.cache_root / args.split)
    baseline, train_hashes = train_baseline(train_shards, args.dataset, args.property_name)
    if baseline["count"] + baseline["invalid_targets"] != expected_train:
        raise ValueError("Training source count does not match manifest")
    device = torch.device(args.device)
    if args.model_format == "released-alm":
        from applications.omnimodal.released_alm import ReleasedCore

        model = ReleasedCore(args.checkpoint, device)
        orb_sha = args.orb_checkpoint_sha256
        checkpoint_hashes = {
            "lora_adapter/adapter_model.safetensors": sha256_file(
                args.checkpoint / "lora_adapter/adapter_model.safetensors"
            ),
            "projector_and_state.pt": sha256_file(args.checkpoint / "projector_and_state.pt"),
        }
    else:
        model, cfg = load_model(args.checkpoint, args.config, device, route="crystal")
        orb_sha = cfg.data.orb_checkpoint_sha256
        checkpoint_hashes = {"model.safetensors": sha256_file(args.checkpoint / "model.safetensors")}
    records, complete = evaluate(
        model, pairs, dataset=args.dataset, split=args.split, property_name=args.property_name,
        checkpoint_sha256=orb_sha, max_new_tokens=args.max_new_tokens,
        device=device, limit=args.limit, released=args.model_format == "released-alm",
    )
    if complete and len(records) != expected_heldout:
        raise ValueError("Held-out source count does not match manifest")
    result = {
        "dataset": args.dataset, "split": args.split, "property": args.property_name,
        "unit_declared": args.unit, "unit_independently_verified": False,
        "complete": complete, "max_new_tokens": args.max_new_tokens,
        "device": str(device),
        "autocast_dtype": "bfloat16" if args.model_format == "prism" and device.type != "cpu" else None,
        "checkpoint": str(args.checkpoint.resolve()),
        "config": str(args.config.resolve()) if args.config else None,
        "model_format": args.model_format, "checkpoint_hashes": checkpoint_hashes,
        "released_base_revision": (
            getattr(model.model.llm.config, "_commit_hash", None)
            if args.model_format == "released-alm" else None
        ),
        "checkpoint_sha256": checkpoint_hashes.get("model.safetensors"),
        "config_sha256": sha256_file(args.config) if args.config else None, "orb_checkpoint_sha256": orb_sha,
        "train": baseline, "train_shards": train_hashes,
        "source_manifest_sha256": sha256_file(manifest_path),
        "expected_heldout_records": expected_heldout,
        "heldout_cache_manifests": [
            {"shard": shard.name, "manifest_sha256": sha256_file(cache / "manifest.json")}
            for shard, cache in pairs
        ],
        "metrics": metrics(records, baseline["mean"]), "records": records,
        "leakage_audit_complete": False,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
