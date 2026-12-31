"""Evaluate fixed-composition ALM Edit generation on a staged held-out bucket."""

from __future__ import annotations

import argparse
import io
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from applications.omnimodal.eval_dream import load_model, sha256_file
from ase.data import atomic_numbers
from ase.formula import Formula
from ase.io import read
from src.data.alm_cached_shard import iter_cached_shard
from src.data.alm_dataset import _iter_source_shard
from src.data.alm_tasks import (
    ALMEditSequenceTooLong,
    format_alm_edit_prompt,
    prepare_alm_edit_target,
)
from src.data.omnimodal_builder import _require_cached_shards

_EXPLICIT_COMPOSITION = re.compile(
    r"^Build the structure of ([A-Z][A-Za-z0-9]*) where ([A-Z][a-z]?) is at the vertex "
    r"and ([0-9]+) atoms are present$"
)


def input_composition(record):
    """Recognize only a prompt template explicitly specifying formula and atom count."""
    prompt = record.get("user_prompt")
    match = _EXPLICIT_COMPOSITION.fullmatch(prompt.strip()) if isinstance(prompt, str) else None
    if not match:
        return None
    try:
        formula = Formula(match.group(1), strict=True).count()
    except ValueError:
        return None
    count = int(match.group(3))
    formula_atoms = sum(formula.values())
    if not formula or match.group(2) not in formula or count < 2 or formula_atoms < 1 or count % formula_atoms:
        return None
    if any(symbol not in atomic_numbers or symbol == "X" for symbol in formula):
        return None
    return [atomic_numbers[symbol] for symbol, amount in formula.items()
            for _ in range(amount * (count // formula_atoms))]


def score_cif(cif, expected, target):
    """Validate CIF geometry and compare atomic multisets; not a stability test."""
    if not isinstance(cif, str) or not cif.strip():
        return {"status": "invalid_cif", "reason": "empty CIF"}
    try:
        atoms = read(io.BytesIO(cif.encode("utf-8")), format="cif")
    except (ValueError, KeyError, IndexError, AssertionError, UnicodeError) as exc:
        return {"status": "invalid_cif", "reason": str(exc)}
    numbers = atoms.get_atomic_numbers()
    cell = atoms.cell.array
    positions = atoms.get_positions()
    if len(numbers) < 2 or not np.isfinite(cell).all() or not np.isfinite(positions).all():
        return {"status": "invalid_geometry", "reason": "nonfinite or too few atoms"}
    volume = float(np.linalg.det(cell))
    if not math.isfinite(volume) or volume < 1e-3 or volume / len(numbers) > 100:
        return {"status": "invalid_geometry", "reason": "cell volume outside ALM target limits"}
    distances = atoms.get_all_distances(mic=True)
    if not np.isfinite(distances).all():
        return {"status": "invalid_geometry", "reason": "nonfinite distances"}
    shortest = float(distances[np.triu_indices(len(numbers), k=1)].min())
    actual = Counter(numbers.tolist())
    return {
        "status": "ok", "atom_count": len(numbers), "volume": volume,
        "minimum_periodic_distance": shortest,
        "minimum_distance_at_least_0_5_angstrom": shortest >= 0.5,
        "matches_conditioned_composition": actual == Counter(expected),
        "matches_target_composition": actual == Counter(target),
    }


def evaluate(model, pairs, *, protocol, checkpoint_sha256, device, diffusion_steps,
             guidance_scale, num_samples, limit):
    if protocol not in ("strict_input", "oracle_target"):
        raise ValueError("Unknown Edit composition protocol")
    if diffusion_steps < 1 or num_samples < 1 or (limit is not None and limit < 1):
        raise ValueError("Sampling steps, samples, and limit must be positive")
    if not math.isfinite(guidance_scale):
        raise ValueError("guidance_scale must be finite")
    rows = []
    model.eval()
    for source, cache in pairs:
        excluded = {}
        if cache is None:
            samples = list(_iter_source_shard(source))
        else:
            manifest = json.loads((cache / "manifest.json").read_text())
            excluded = {item["key"]: item["reason"] for item in manifest.get("excluded", [])}
            samples = list(iter_cached_shard(
                source, cache, structure_field="input_atoms_struct", checkpoint_sha256=checkpoint_sha256,
            ))
        for key, sample, crystal in samples:
            if limit is not None and len(rows) >= limit:
                return rows, False
            record = sample["record"]
            row = {"shard": source.name, "key": key, "row_id": record.get("row_id"),
                   "source": sample.get("source"), "source_index": sample.get("source_index"),
                   "user_prompt": record.get("user_prompt"), "assistant_anchor": record.get("assistant_anchor"),
                   "protocol": protocol, "status": None, "outputs": []}
            try:
                target = prepare_alm_edit_target(record.get("atoms_struct"))
            except ValueError as exc:
                row.update(status="invalid_target", reason=str(exc))
                rows.append(row)
                continue
            target_numbers = target["atomic_numbers"].tolist()
            conditioned = target_numbers if protocol == "oracle_target" else input_composition(record)
            if conditioned is None:
                row.update(status="composition_unavailable")
                rows.append(row)
                continue
            try:
                formatted = format_alm_edit_prompt(
                    record, model.backbone_tokenizer, crystal=crystal,
                    max_crystal_atoms=model.config.max_crystal_atoms,
                    max_merged_length=model.config.max_merged_seq_length,
                )
            except ALMEditSequenceTooLong as exc:
                row.update(status="overlength", reason=str(exc))
                rows.append(row)
                continue
            inputs = {"text": formatted["text"].unsqueeze(0).to(device)}
            if crystal is not None:
                inputs["crystal"] = [crystal.to(device)]
            # MatterGen's lattice inverse requires full precision, including during sampling.
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                output = model.predict(
                    inputs, requested_outputs=["crystal"],
                    decoder_kwargs={"crystal": {"atomic_numbers": conditioned, "num_samples": num_samples,
                                                "diffusion_steps": diffusion_steps, "guidance_scale": guidance_scale}},
                ).predictions["crystal"]
            if not isinstance(output, list) or len(output) != num_samples:
                raise ValueError(f"Unexpected crystal output for {source}/{key}")
            row["conditioned_atomic_numbers"] = conditioned
            row["target_atomic_numbers"] = target_numbers
            row["outputs"] = [
                {"cif": cif, **score_cif(cif, conditioned, target_numbers)} for cif in output
            ]
            row["status"] = "generated"
            rows.append(row)
        if excluded:
            for key, sample, _ in _iter_source_shard(source):
                if key not in excluded:
                    continue
                if limit is not None and len(rows) >= limit:
                    return rows, False
                rows.append({"shard": source.name, "key": key, "row_id": sample["record"].get("row_id"),
                             "protocol": protocol, "status": "cache_excluded", "reason": excluded[key], "outputs": []})
    return rows, True


def summarize(rows):
    outputs = [output for row in rows for output in row["outputs"]]
    valid = [output for output in outputs if output["status"] == "ok"]
    generated = sum(row["status"] == "generated" for row in rows)
    return {
        "records": len(rows),
        "generated_records": generated,
        "record_generation_coverage": generated / len(rows) if rows else None,
        "record_status_counts": dict(sorted(Counter(row["status"] for row in rows).items())),
        "generated_outputs": len(outputs),
        "output_status_counts": dict(sorted(Counter(output["status"] for output in outputs).items())),
        "valid_geometry_outputs": len(valid),
        "valid_geometry_fraction": len(valid) / len(outputs) if outputs else None,
        "conditioned_composition_matches": sum(output["matches_conditioned_composition"] for output in valid),
        "target_composition_matches": sum(output["matches_target_composition"] for output in valid),
        "minimum_distance_heuristic_passes": sum(
            output["minimum_distance_at_least_0_5_angstrom"] for output in valid
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True, help="ALM generation directory")
    parser.add_argument("--cache-root", type=Path, help="Matching Orb generation directory")
    parser.add_argument("--bucket", choices=("app", "atomtxt", "doping", "ood", "polymorph"), required=True)
    parser.add_argument("--protocol", choices=("strict_input", "oracle_target"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source_dir = args.source_root / args.bucket / "eval"
    manifest_path = args.source_root / args.bucket / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != "alm-source-records-v1" or manifest.get("complete") is not True:
        raise ValueError("Invalid ALM source manifest")
    expected = manifest["splits"]["eval"]["samples"]
    if args.bucket in ("atomtxt", "doping", "polymorph"):
        if args.cache_root is None:
            parser.error("Input-structure buckets require --cache-root")
        pairs = _require_cached_shards(source_dir, args.cache_root / args.bucket / "eval")
    else:
        pairs = [(path, None) for path in sorted(source_dir.glob("shard-*.tar"))]
        if not pairs:
            raise FileNotFoundError(f"No source shards under {source_dir}")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, cfg = load_model(args.checkpoint, args.config, device, route="crystal_edit")
    rows, complete = evaluate(
        model, pairs, protocol=args.protocol, checkpoint_sha256=cfg.data.orb_checkpoint_sha256,
        device=device, diffusion_steps=args.diffusion_steps, guidance_scale=args.guidance_scale,
        num_samples=args.num_samples, limit=args.limit,
    )
    if not rows:
        raise ValueError("Held-out Edit split is empty")
    if complete and len(rows) != expected:
        raise ValueError(f"Expected {expected} held-out records, got {len(rows)}")
    result = {
        "bucket": args.bucket, "protocol": args.protocol, "complete": complete,
        "metrics": summarize(rows),
        "records": rows, "seed": args.seed, "diffusion_steps": args.diffusion_steps,
        "guidance_scale": args.guidance_scale, "num_samples": args.num_samples,
        "device": str(device), "autocast_enabled": False,
        "checkpoint": str(args.checkpoint.resolve()), "config": str(args.config.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint / "model.safetensors"),
        "config_sha256": sha256_file(args.config), "manifest_sha256": sha256_file(manifest_path),
        "shards": [{"source": str(source.resolve()), "source_sha256": sha256_file(source),
                    "cache": str(cache.resolve()) if cache else None,
                    "cache_manifest_sha256": sha256_file(cache / "manifest.json") if cache else None}
                   for source, cache in pairs],
        "holdout_warning": "Cross-bucket structure overlap has not been ruled out.",
    }
    with args.output.open("x", encoding="utf-8") as writer:
        json.dump(result, writer, indent=2, allow_nan=False)
        writer.write("\n")


if __name__ == "__main__":
    main()
