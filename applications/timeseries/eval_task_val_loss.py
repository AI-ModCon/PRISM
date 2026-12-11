#!/usr/bin/env python3
"""Held-out validation loss per task (e.g. SciTS text vs numerical) for checkpoints.

Uses the same loader and loss as the trainer's ``validation_per_source``
records (``src/training/validation.py``), but by default makes a full pass
over every source's validation split.

Example:
    python applications/timeseries/eval_task_val_loss.py \\
        --checkpoint outputs/<ID>/<date>/<time>/checkpoints/step_5000

Writes ``<checkpoint>/task_val_loss.json`` unless ``--output`` is given.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logger = logging.getLogger("eval_task_val_loss")

DEFAULT_DATASET_ROOT = "/lus/flare/projects/ModCon/pemami/data/SciTS-task-split"
DEFAULT_DATASET_CONFIG = "src/conf/data/scits_task_mixture.yaml"
DEFAULT_DATASET_GROUPS = "scits_tasks"


def find_run_config(checkpoint: Path) -> Path:
    """Locate the Hydra ``config.yaml`` of the run that wrote ``checkpoint``."""
    for parent in [checkpoint, *checkpoint.parents][:4]:
        candidate = parent / ".hydra" / "config.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No .hydra/config.yaml found above {checkpoint}; pass --config")


def default_device() -> str:
    import torch

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_model(config_path: Path):
    """Model and tokenizer configured exactly like the training run."""
    from omegaconf import OmegaConf

    from src.hf_cache import load_cached_tokenizer
    from src.model import UnifiedTransformer
    from src.train import build_model_config

    cfg = OmegaConf.load(config_path)
    model_config = build_model_config(cfg)
    model = UnifiedTransformer(model_config)
    tokenizer_id = model_config.llm_tokenizer_id or model_config.llm_backbone_id
    tokenizer = load_cached_tokenizer(tokenizer_id, trust_remote_code=True)
    backbone_tokenizer = getattr(model, "backbone_tokenizer", None)
    if backbone_tokenizer is not None and len(backbone_tokenizer) > len(tokenizer):
        tokenizer = backbone_tokenizer
    model.tokenizer = tokenizer
    return model, tokenizer, model_config


def evaluate_checkpoint(
    model,
    tokenizer,
    model_config,
    checkpoint: Path,
    sources: dict,
    args,
) -> dict:
    import torch

    from src.training.distributed import load_model_weights_only
    from src.training.validation import build_task_validation_loader, evaluate_loss, subset_stride

    step = load_model_weights_only(model, str(checkpoint), device="cpu")
    model.to(args.device)
    model.eval()
    tasks = {}
    for name, src in sources.items():
        stride = 1
        if args.subset_samples:
            stride = subset_stride(src["val_samples"], args.subset_samples)
        loader = build_task_validation_loader(
            src["shards"],
            tokenizer,
            model_config,
            batch_size=args.batch_size,
            max_length=args.max_length,
            max_seq_length=args.max_seq_length,
            stride=stride,
        )
        t0 = time.time()
        result = evaluate_loss(
            model,
            loader,
            args.device,
            max_batches=args.max_batches,
            autocast_dtype=None if args.no_autocast else torch.bfloat16,
        )
        result["stride"] = stride
        result["val_samples_available"] = src["val_samples"]
        result["seconds"] = round(time.time() - t0, 1)
        tasks[name] = result
        loss = result["loss"]
        logger.info(
            f"{checkpoint} [{name}] loss={'nan' if loss is None else f'{loss:.4f}'} "
            f"batches={result['batches']} samples={result['samples']}"
        )
    return {
        "checkpoint": str(checkpoint),
        "step": int(step),
        "dataset_root": args.dataset_root,
        "dataset_config": args.dataset_config,
        "dataset_groups": args.dataset_groups,
        "batch_size": args.batch_size,
        "max_batches": args.max_batches,
        "subset_samples": args.subset_samples,
        "loss_definition": "mean over batches of the training loss (forward_training_batch)",
        "tasks": tasks,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", nargs="+", required=True, type=Path, help="checkpoint step dir(s)")
    p.add_argument("--config", type=Path, help="run Hydra config.yaml (default: found above the checkpoint)")
    p.add_argument("--dataset-root", default=os.environ.get("DATASET_ROOT", DEFAULT_DATASET_ROOT))
    p.add_argument("--dataset-config", default=os.environ.get("DATASET_CONFIG", DEFAULT_DATASET_CONFIG))
    p.add_argument("--dataset-groups", default=DEFAULT_DATASET_GROUPS,
                   help="group(s) or preset; preset weights are ignored so every source is evaluated")
    p.add_argument("--tasks", nargs="+", help="only evaluate these sources (e.g. scits_text)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-batches", type=int, help="cap batches per task (default: full split)")
    p.add_argument("--subset-samples", type=int,
                   help="evaluate an evenly spaced subset of about this many samples per task")
    p.add_argument("--max-length", type=int, default=2048, help="tokenizer truncation length")
    p.add_argument("--max-seq-length", type=int, default=int(os.environ.get("MAX_SEQ_LENGTH", "2048")))
    p.add_argument("--device", default=None)
    p.add_argument("--no-autocast", action="store_true", help="disable bf16 autocast on xpu/cuda")
    p.add_argument("--output", type=Path, help="output JSON (only valid with one checkpoint)")
    p.add_argument("--overwrite", action="store_true", help="recompute even if the output exists")
    args = p.parse_args(argv)
    if args.output and len(args.checkpoint) > 1:
        p.error("--output requires a single --checkpoint")
    args.device = args.device or default_device()
    return args


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = parse_args(argv)
    args.checkpoint = [c.resolve() for c in args.checkpoint]
    args.config = args.config.resolve() if args.config else None
    args.output = args.output.resolve() if args.output else None
    if os.path.exists(args.dataset_config):
        args.dataset_config = os.path.abspath(args.dataset_config)
    os.chdir(ROOT)

    from src.training.validation import discover_validation_sources

    sources = discover_validation_sources(args.dataset_config, args.dataset_groups, args.dataset_root)
    if args.tasks:
        missing = sorted(set(args.tasks) - set(sources))
        if missing:
            raise SystemExit(f"Unknown task(s) {missing}; available: {sorted(sources)}")
        sources = {k: v for k, v in sources.items() if k in args.tasks}
    if not sources:
        raise SystemExit(f"No validation shards for {args.dataset_groups} under {args.dataset_root}")
    logger.info(f"Tasks: { {k: len(v['shards']) for k, v in sources.items()} } (shards)")

    built = {}  # config path -> (model, tokenizer, model_config); reused across checkpoints
    for checkpoint in args.checkpoint:
        output = args.output or checkpoint / "task_val_loss.json"
        if output.exists() and not args.overwrite:
            logger.info(f"{output} exists; skipping (use --overwrite)")
            continue
        config_path = args.config or find_run_config(checkpoint).resolve()
        if config_path not in built:
            built.clear()
            built[config_path] = build_model(config_path)
        model, tokenizer, model_config = built[config_path]
        result = evaluate_checkpoint(model, tokenizer, model_config, checkpoint, sources, args)
        result["config"] = str(config_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        logger.info(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
