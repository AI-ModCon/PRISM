"""Generate ALM Bench Table 3 candidates with a PRISM checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from applications.omnimodal.alm_bench_protocol import conditioned_numbers, select_rows
from applications.omnimodal.eval_dream import load_model, sha256_file
from src.data.alm_cached_shard import iter_cached_shard
from src.data.alm_dataset import _iter_source_shard
from src.data.alm_tasks import ALMEditSequenceTooLong, format_alm_edit_prompt
from src.data.omnimodal_builder import _require_cached_shards


def generate(model, selected, crystals, *, task, device, num_samples, diffusion_steps, guidance_scale,
             released=False):
    """Yield rows in benchmark order without exposing target structures to the model."""
    for _, row_id, shard, key, sample, metadata in selected:
        record = sample["record"]
        row = {
            "row_id": row_id, "shard": shard.name, "key": key,
            "source": sample["source"], "source_index": sample["source_index"],
            "user_prompt": record["user_prompt"], "input_atoms_struct": record.get("input_atoms_struct"),
            "task_metadata": metadata, "status": None, "candidates": [],
        }
        crystal = crystals.get((shard.name, key))
        if crystal is None:
            row["status"] = "cache_excluded"
            yield row
            continue
        try:
            numbers = conditioned_numbers(task, record, metadata)
        except ValueError as exc:
            row.update(status="composition_unavailable", reason=str(exc))
            yield row
            continue
        if released:
            try:
                output = model.generate_edit({"user_prompt": record["user_prompt"]}, crystal, numbers, num_samples)
            except RuntimeError as exc:
                if not str(exc).startswith("prompt was truncated:"):
                    raise
                row.update(status="overlength", reason=str(exc))
                yield row
                continue
        else:
            try:
                formatted = format_alm_edit_prompt(
                    record, model.backbone_tokenizer, crystal=crystal,
                    max_crystal_atoms=model.config.max_crystal_atoms,
                    max_merged_length=model.config.max_merged_seq_length,
                )
            except ALMEditSequenceTooLong as exc:
                row.update(status="overlength", reason=str(exc))
                yield row
                continue
            inputs = {"text": formatted["text"].unsqueeze(0).to(device), "crystal": [crystal.to(device)]}
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                output = model.predict(
                    inputs, requested_outputs=["crystal"],
                    decoder_kwargs={"crystal": {
                        "atomic_numbers": numbers, "num_samples": num_samples,
                        "diffusion_steps": diffusion_steps, "guidance_scale": guidance_scale,
                    }},
                ).predictions["crystal"]
        if not isinstance(output, list) or len(output) != num_samples:
            raise ValueError(f"Unexpected number of crystal candidates for {row_id}")
        if any(not isinstance(candidate, str) for candidate in output):
            raise ValueError(f"Non-string crystal candidate for {row_id}")
        row.update(status="generated", conditioned_atomic_numbers=numbers, candidates=output)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-format", choices=("prism", "released-alm"), default="prism")
    parser.add_argument("--orb-checkpoint-sha256", help="Orb feature checkpoint SHA-256 for released ALM")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--task", choices=("atomtxt", "polymorph", "doping", "strain"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--max-rows", type=int, default=0, help="0 selects every eligible row")
    selection.add_argument("--rows-per-cell", type=int, help="Fixed number of hash-ordered rows per cell")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--guidance-scale", type=float, default=0.5)
    args = parser.parse_args()
    if args.model_format == "prism" and args.config is None:
        parser.error("--config is required for PRISM checkpoints")
    if args.model_format == "released-alm" and (args.config is not None or not args.orb_checkpoint_sha256):
        parser.error("released ALM requires --orb-checkpoint-sha256 and does not use --config")
    if (args.max_rows < 0 or (args.rows_per_cell is not None and args.rows_per_cell < 1)
            or args.num_samples < 1 or args.diffusion_steps < 1 or not math.isfinite(args.guidance_scale)):
        parser.error("row limit, sampling arguments, or guidance scale are invalid")
    if args.output.exists():
        raise FileExistsError(args.output)
    bucket = "doping" if args.task == "strain" else args.task
    manifest_path = args.source_root / bucket / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != "alm-source-records-v1" or manifest.get("complete") is not True:
        raise ValueError(f"Invalid source manifest: {manifest_path}")
    pairs = _require_cached_shards(
        args.source_root / bucket / "eval", args.cache_root / bucket / "eval"
    )
    source_rows = [
        (shard, key, sample)
        for shard, _ in pairs for key, sample, _ in _iter_source_shard(shard)
    ]
    if len(source_rows) != manifest["splits"]["eval"]["samples"]:
        raise ValueError("Edit source count does not match the manifest")
    selected = select_rows(
        source_rows, args.task, seed=args.seed, max_rows=args.max_rows, rows_per_cell=args.rows_per_cell
    )
    if not selected:
        raise ValueError("No eligible ALM Bench rows")
    selected_keys = {(shard.name, key) for _, _, shard, key, _, _ in selected}
    device = torch.device(args.device)
    if args.model_format == "released-alm":
        from applications.omnimodal.released_alm import ReleasedEdit

        model = ReleasedEdit(args.checkpoint, device, args.diffusion_steps, args.guidance_scale)
        orb_sha = args.orb_checkpoint_sha256
        checkpoint_hashes = {
            str(path.relative_to(args.checkpoint)): sha256_file(path)
            for path in (
                args.checkpoint / "llm_full_ft/qwen3_state_dict.pt",
                args.checkpoint / "projector_and_state.pt", args.checkpoint / "atoms_mapper.pt",
                args.checkpoint / "csp_backbone/lightning_logs/version_0/checkpoints/last.ckpt",
                args.checkpoint / "csp_backbone/config.yaml",
            )
        }
    else:
        model, cfg = load_model(args.checkpoint, args.config, device, route="crystal_edit")
        model.eval()
        orb_sha = cfg.data.orb_checkpoint_sha256
        checkpoint_hashes = {"model.safetensors": sha256_file(args.checkpoint / "model.safetensors")}
    crystals = {}
    excluded = set()
    for shard, cache in pairs:
        cache_manifest = json.loads((cache / "manifest.json").read_text())
        excluded.update((shard.name, item["key"]) for item in cache_manifest.get("excluded", []))
        for key, _, crystal in iter_cached_shard(
            shard, cache, structure_field="input_atoms_struct",
            checkpoint_sha256=orb_sha,
        ):
            if (shard.name, key) in selected_keys:
                crystals[(shard.name, key)] = crystal
    missing = selected_keys - crystals.keys() - excluded
    if missing:
        raise ValueError(f"Selected rows missing from Orb cache: {sorted(missing)}")
    torch.manual_seed(args.seed)
    header = {
        "type": "header", "format": "prism-alm-bench-generations-v1", "task": args.task,
        "num_samples": args.num_samples, "selected_rows": len(selected), "seed": args.seed,
        "rows_per_cell": args.rows_per_cell,
        "diffusion_steps": args.diffusion_steps, "guidance_scale": args.guidance_scale,
        "model_format": args.model_format, "checkpoint_hashes": checkpoint_hashes,
        "released_base_revision": (
            getattr(model.model.llm.config, "_commit_hash", None)
            if args.model_format == "released-alm" else None
        ),
        "config_sha256": sha256_file(args.config) if args.config else None, "orb_checkpoint_sha256": orb_sha,
        "source_manifest_sha256": sha256_file(manifest_path),
        "shards": [{"source": shard.name, "source_sha256": sha256_file(shard),
                    "cache_manifest_sha256": sha256_file(cache / "manifest.json")}
                   for shard, cache in pairs],
    }
    with args.output.open("x", encoding="utf-8") as writer:
        writer.write(json.dumps(header, allow_nan=False) + "\n")
        for row in generate(
            model, selected, crystals, task=args.task, device=device, num_samples=args.num_samples,
            diffusion_steps=args.diffusion_steps, guidance_scale=args.guidance_scale,
            released=args.model_format == "released-alm",
        ):
            writer.write(json.dumps({"type": "row", **row}, allow_nan=False) + "\n")
            writer.flush()
        writer.write(json.dumps({"type": "footer", "rows": len(selected)}) + "\n")


if __name__ == "__main__":
    main()
