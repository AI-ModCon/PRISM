#!/usr/bin/env python3
"""Evaluate saved joint-run checkpoints on SciTS QA validation shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from applications.timeseries.eval_task_val_loss import (  # noqa: E402
    build_model,
    default_device,
    find_run_config,
)
from applications.timeseries.score_scits_qa import score_records  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for block in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_checkpoint(model, checkpoint: Path, config_path: Path) -> int | str:
    from omegaconf import OmegaConf
    from safetensors import safe_open
    from src.training.distributed import load_model_weights_only

    cfg = OmegaConf.load(config_path)
    lora_enabled = cfg.training.get("lora_enabled", False)
    if lora_enabled:
        from src.utils.lora_utils import _load_adapter_meta, apply_lora_torchtune

        if getattr(model, "backbone", None) is None:
            raise ValueError("LoRA configuration requires a model backbone")
        rank = cfg.training.lora_r
        alpha = cfg.training.lora_alpha
        dropout = cfg.training.lora_dropout
        configured_targets = cfg.training.get("lora_target_modules")
        targets = None if configured_targets is None else list(configured_targets)
        metadata = _load_adapter_meta(str(checkpoint / "lora_adapter.pt"))
        if metadata is not None and (
            metadata.get("rank") != rank or metadata.get("alpha") != alpha
            or metadata.get("target_modules") != targets
        ):
            raise ValueError("LoRA adapter metadata does not match the saved configuration")
        model.backbone = apply_lora_torchtune(
            model.backbone, rank=rank, alpha=alpha, dropout=dropout, target_modules=targets,
        )
    elif (checkpoint / "lora_adapter.pt").exists():
        raise ValueError("LoRA adapter exists but is disabled in the saved configuration")
    weights = checkpoint / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as archive:
        saved_shapes = {
            key.removeprefix("module."): tuple(archive.get_slice(key).get_shape())
            for key in archive.keys()
        }
        if len(saved_shapes) != len(archive.keys()):
            raise ValueError("Checkpoint contains duplicate keys after removing the DDP prefix")
    saved = set(saved_shapes)
    if not lora_enabled and any("lora_a" in key or "lora_b" in key for key in saved):
        raise ValueError("Checkpoint contains LoRA weights but LoRA is disabled in the saved configuration")
    if any(key.startswith("decoders.crystal.backend._diffusion_module.") for key in saved):
        if "crystal" not in model.decoders:
            raise ValueError("Checkpoint has a crystal backend but the configured model does not")
        model.decoders["crystal"].backend.ensure_loaded()
    state = model.state_dict()
    expected = set(state)
    missing = expected - saved
    unexpected = saved - expected
    # Accelerate may save only one name for tied weights.
    saved_storage = {
        (value.untyped_storage().data_ptr(), value.storage_offset(), tuple(value.shape), tuple(value.stride()))
        for key, value in state.items() if key in saved and value.numel()
    }
    missing = {
        key for key in missing
        if not any(skip in key for skip in ("_encoder_frozen_cache", "position_ids"))
        and (
            not state[key].numel()
            or (state[key].untyped_storage().data_ptr(), state[key].storage_offset(),
                tuple(state[key].shape), tuple(state[key].stride())) not in saved_storage
        )
    }
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint/model mismatch: missing={sorted(missing)[:10]}, "
            f"unexpected={sorted(unexpected)[:10]}"
        )
    shape_mismatch = [
        key for key in saved & expected if saved_shapes[key] != tuple(state[key].shape)
    ]
    if shape_mismatch:
        raise ValueError(f"Checkpoint/model tensor shapes differ: {sorted(shape_mismatch)[:10]}")
    return load_model_weights_only(model, str(checkpoint), device="cpu")


def _prepare_sample(raw: dict[str, Any], transform, model_config, ts_tokens: int):
    """Apply the training transform and retain only the supervised prompt prefix."""
    from src.data.multi_webdataset import MultiWebDataset
    from src.data.omnimodal_builder import _InterleavedSciTSDataset

    required = ("ts.npy", "text", "meta.json")
    if any(raw.get(key) is None for key in required):
        raise ValueError(f"Incomplete SciTS sample {raw.get('__key__')!r}")
    metadata = json.loads(raw["meta.json"])
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid metadata for {raw.get('__key__')!r}")
    if raw.get("gt_ts.npy") is not None:
        raise ValueError(f"Numerical target in QA split: {raw.get('__key__')!r}")
    caption = raw["text"].decode("utf-8")
    if not caption.startswith("Question:") or "Answer:" not in caption:
        raise ValueError(f"Missing QA prompt/answer delimiter: {raw.get('__key__')!r}")
    processed = MultiWebDataset._process_time_series_sample(
        None, (raw["ts.npy"], raw["text"], metadata, None, None)
    )
    sample = transform.transform_sample(processed)
    if sample is None:
        raise ValueError(f"Training transform rejected {raw.get('__key__')!r}")
    prompt_len = sample["_prompt_len"]
    if prompt_len <= 0:
        raise ValueError(f"Empty prompt for {raw.get('__key__')!r}")
    head = caption.partition("Answer:")[0] + "Answer:"
    prompt_ids = transform.tokenizer(
        head, return_tensors="pt", padding=False, truncation=True, max_length=transform.max_length
    ).input_ids.squeeze(0)
    if not torch.equal(sample["text"][:prompt_len], prompt_ids):
        raise ValueError(f"Prompt/answer token boundary is not prefix-stable for {raw.get('__key__')!r}")
    max_length = int(getattr(model_config, "max_merged_seq_length", 2048) or 2048)
    text_budget = max_length - ts_tokens
    markers = tuple(model_config.modality_start_end_token_indices["time_series"])
    added_markers = not (sample["text"] == markers[0]).any().item()
    adapted = list(_InterleavedSciTSDataset([sample], markers, text_budget=text_budget))
    if not adapted:
        return metadata, None
    sample = adapted[0]
    prompt_len += 2 if added_markers else 0
    sample["text"] = sample["text"][:prompt_len]
    starts = (sample["text"] == markers[0]).nonzero().flatten()
    ends = (sample["text"] == markers[1]).nonzero().flatten()
    if len(starts) != 1 or len(ends) != 1 or ends[0] != starts[0] + 1:
        raise ValueError(f"Prompt must contain exactly one adjacent time-series marker pair: {raw.get('__key__')!r}")
    sample["text_labels"] = torch.full_like(sample["text"], -100)
    return metadata, sample


def _sample_identities(shards: list[Path], per_dataset: int, seed: int):
    import webdataset as wds

    if per_dataset < 1:
        raise ValueError("sample_per_dataset must be positive")
    groups: dict[str, list[str]] = {}
    seen: set[tuple[str, str]] = set()
    dataset = wds.WebDataset([str(shard) for shard in shards], nodesplitter=None,
                             shardshuffle=False, empty_check=False)
    for raw in dataset:
        if raw.get("meta.json") is None:
            raise ValueError(f"Missing metadata for {raw.get('__key__')!r}")
        metadata = json.loads(raw["meta.json"])
        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid metadata for {raw.get('__key__')!r}")
        dataset_id, sample_id = metadata.get("task_id"), metadata.get("id")
        if not all(isinstance(value, str) and value for value in (dataset_id, sample_id)):
            raise ValueError("Sampling requires string task_id and id")
        identity = (dataset_id, sample_id)
        if identity in seen:
            raise ValueError(f"Duplicate sample: {identity}")
        seen.add(identity)
        groups.setdefault(dataset_id, []).append(sample_id)
    if not groups:
        raise ValueError("Validation split is empty")
    selected = set()
    counts = {}

    def rank(dataset_id, sample_id):
        data = json.dumps([seed, dataset_id, sample_id], ensure_ascii=True).encode()
        return hashlib.sha256(data).digest(), sample_id

    for dataset_id, ids in sorted(groups.items()):
        chosen = [sample_id for _, sample_id in
                  sorted(rank(dataset_id, sample_id) for sample_id in ids)[:per_dataset]]
        selected.update((dataset_id, sample_id) for sample_id in chosen)
        counts[dataset_id] = {"available": len(ids), "selected": len(chosen)}
    return selected, counts


def evaluate(model, tokenizer, model_config, shards: list[Path], *, device: str,
             max_new_tokens: int, limit: int | None = None,
             sample_per_dataset: int | None = None, sample_seed: int = 0) -> dict[str, Any]:
    import webdataset as wds
    from src.config import DYNAMIC_LENGTH_TS_PROJECTORS
    from src.data.collate import MultimodalCollator
    from src.data.multi_webdataset import ModalityAwareWebDatasetWrapper

    if not model_config.is_interleaved_qa or "time_series" not in model.encoders:
        raise ValueError("Joint SciTS evaluation requires an interleaved model with a time-series encoder")
    if max_new_tokens < 1 or (limit is not None and limit < 1):
        raise ValueError("max_new_tokens and limit must be positive")
    if limit is not None and sample_per_dataset is not None:
        raise ValueError("limit and sample_per_dataset cannot be combined")
    selected, sample_counts = (None, None)
    if sample_per_dataset is not None:
        selected, sample_counts = _sample_identities(shards, sample_per_dataset, sample_seed)
    ts_tokens = int(model.encoders["time_series"].tokens_per_instance())
    max_length = int(getattr(model_config, "max_merged_seq_length", 2048) or 2048)
    if not 0 < ts_tokens < max_length:
        raise ValueError(f"Invalid time-series token reservation: {ts_tokens}")
    transform = ModalityAwareWebDatasetWrapper.sample_transform(
        tokenizer, "time_series", model_config=model_config, max_length=max_length - ts_tokens + 1
    )
    collator = MultimodalCollator(
        tokenizer, max_seq_length=None,
        passthrough_time_series=model_config.ts_projector in DYNAMIC_LENGTH_TS_PROJECTORS,
    )
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define pad and EOS token IDs")
    dataset = wds.WebDataset([str(shard) for shard in shards], nodesplitter=None,
                             shardshuffle=False, empty_check=False)
    records, exclusions = [], []
    seen = 0
    model.eval()
    for raw in dataset:
        if limit is not None and seen >= limit:
            break
        if selected is not None:
            metadata = json.loads(raw["meta.json"])
            if (metadata["task_id"], metadata["id"]) not in selected:
                continue
        seen += 1
        metadata, sample = _prepare_sample(raw, transform, model_config, ts_tokens)
        if sample is None:
            exclusions.append({"id": metadata.get("id"), "task_id": metadata.get("task_id"),
                               "reason": "training_text_budget"})
            continue
        merged_length = len(sample["text"]) - 2 + ts_tokens
        if merged_length + max_new_tokens > max_length:
            raise ValueError(
                f"Generation would exceed merged context for {metadata.get('id')}: "
                f"{merged_length} + {max_new_tokens} > {max_length}"
            )
        batch = collator([sample])
        batch = {
            key: value.to(device) if torch.is_tensor(value) else
            [v.to(device) if torch.is_tensor(v) else v for v in value] if isinstance(value, list) else value
            for key, value in batch.items()
        }
        with torch.no_grad(), torch.autocast(
            device_type=torch.device(device).type, dtype=torch.bfloat16,
            enabled=torch.device(device).type in ("cuda", "xpu"),
        ):
            output = model.generate(
                batch, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        if not isinstance(output, torch.Tensor) or output.ndim != 2 or output.shape[0] != 1:
            raise ValueError(f"Unexpected generation output for {metadata.get('id')}")
        ids = output[0].tolist()
        records.append({
            "metadata": metadata,
            "prompt": raw["text"].decode("utf-8").partition("Answer:")[0] + "Answer:",
            "prediction": tokenizer.decode(ids, skip_special_tokens=True),
            "generated_tokens": len(ids),
            "hit_generation_limit": len(ids) >= max_new_tokens and ids[-1] != tokenizer.eos_token_id,
        })
    if not seen:
        raise ValueError("Validation split is empty")
    if not records:
        raise ValueError(f"No evaluable samples; {len(exclusions)} exceeded the training text budget")
    result = score_records(records)
    by_id = {(r["metadata"]["task_id"], r["metadata"]["id"]): r for r in records}
    for dataset_id, dataset_result in result["datasets"].items():
        for record in dataset_result["records"]:
            raw = by_id[(dataset_id, record["id"])]
            record["prompt"] = raw["prompt"]
            record["generated_tokens"] = raw["generated_tokens"]
            record["hit_generation_limit"] = raw["hit_generation_limit"]
    result["selection"] = {"seen": seen, "evaluated": len(records), "excluded": exclusions, "limit": limit}
    if selected is not None:
        if seen != len(selected):
            raise ValueError("Validation shards changed during stratified sampling")
        result["selection"]["sampling"] = {
            "per_dataset": sample_per_dataset, "seed": sample_seed, "datasets": sample_counts,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Training Hydra config (default: locate above checkpoint)")
    parser.add_argument("--val-shards", type=Path, required=True, help="Directory containing held-out .tar shards")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--limit", type=int)
    sampling.add_argument("--sample-per-dataset", type=int,
                          help="Select up to this many samples independently per dataset before generation")
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    config = (args.config or find_run_config(args.checkpoint)).resolve()
    checkpoint = args.checkpoint.resolve()
    shards = sorted(args.val_shards.resolve().glob("*.tar"))
    if not shards:
        raise FileNotFoundError(f"No validation shards under {args.val_shards}")
    model, tokenizer, model_config = build_model(config)
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("A fast tokenizer is required for reproducible tokenizer fingerprinting")
    step = _load_checkpoint(model, checkpoint, config)
    if isinstance(step, bool) or not isinstance(step, int | str) or (isinstance(step, str) and not step):
        raise ValueError(f"Invalid checkpoint step metadata: {step!r}")
    device = args.device or default_device()
    model.to(device)
    result = evaluate(model, tokenizer, model_config, shards, device=device,
                      max_new_tokens=args.max_new_tokens, limit=args.limit,
                      sample_per_dataset=args.sample_per_dataset, sample_seed=args.sample_seed)
    result["provenance"] = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": _sha256(checkpoint / "model.safetensors"),
        "checkpoint_step": step, "config": str(config), "config_sha256": _sha256(config),
        "shards": [{"path": str(path), "sha256": _sha256(path)} for path in shards],
        "device": device, "max_new_tokens": args.max_new_tokens, "generation": "greedy",
        "tokenizer_name": tokenizer.name_or_path,
        "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
        "torch_version": torch.__version__,
    }
    with args.output.open("w", encoding="utf-8") as writer:
        json.dump(result, writer, indent=2, allow_nan=False)
        writer.write("\n")


if __name__ == "__main__":
    main()
