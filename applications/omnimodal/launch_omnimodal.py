#!/usr/bin/env python3
"""Launcher, offline preflight gate, and run-manifest builder for omnimodal runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hierarchical_mixture import resolve_hierarchical_preset
from tools._launch_common import lookup_experiment

DEFAULT_CATALOG = REPO_ROOT / "experiments/omnimodal_training.yaml"
DEFAULT_MIXTURE = REPO_ROOT / "src/conf/data/omnimodal_mixture.yaml"

REGIME_TO_VARIANT = {
    "maximal_frozen": "PRISM-OMNIMODAL-1B-FROZEN",
    "lora": "PRISM-OMNIMODAL-1B-LORA",
    "smoke": "PRISM-OMNIMODAL-1B-SMOKE",
}

PAIR_EXPERIMENTS = {
    f"pair_{modality}_{suffix}": REPO_ROOT / f"experiments/omnimodal_pair_{modality}.yaml"
    for modality in ("crystal", "time_series", "dna")
    for suffix in ("no_text", "tulu3")
}


def _git_sha(repo_root: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _tokenizer_fingerprint(tokenizer_dir: Path) -> str:
    tok_json = tokenizer_dir / "tokenizer.json"
    if tok_json.is_file():
        return hashlib.sha256(tok_json.read_bytes()).hexdigest()
    vocab_json = tokenizer_dir / "vocab.json"
    if vocab_json.is_file():
        return hashlib.sha256(vocab_json.read_bytes()).hexdigest()
    raise FileNotFoundError(f"No tokenizer.json or vocab.json found in {tokenizer_dir}")


def _format_override_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_hydra_overrides(
    *,
    preset: str,
    regime: str,
    seed: int,
    scale: str = "1b",
    experiment_card: Path | None = None,
    catalog_path: Path = DEFAULT_CATALOG,
    mixture_path: Path = DEFAULT_MIXTURE,
) -> tuple[str, dict[str, Any], list[str]]:
    """Resolve catalog variant + hierarchical preset into an ordered Hydra override list."""
    if scale != "1b":
        raise ValueError(f"Unsupported scale {scale!r}; only '1b' is enabled")
    if regime not in REGIME_TO_VARIANT:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {sorted(REGIME_TO_VARIANT)}")

    mixture_cfg = yaml.safe_load(mixture_path.read_text(encoding="utf-8"))
    # Strict validation: rejects unknown presets, missing sources, or unnormalized weights.
    resolve_hierarchical_preset(mixture_cfg, preset, expand_buckets=True)

    variant_id = REGIME_TO_VARIANT[regime]
    _, _, overrides = lookup_experiment(catalog_path, variant_id)
    merged = dict(overrides)
    if preset in PAIR_EXPERIMENTS:
        if regime == "lora" and preset.endswith("_no_text"):
            experiment_path = PAIR_EXPERIMENTS[preset].with_name(
                f"{PAIR_EXPERIMENTS[preset].stem}_lora.yaml"
            )
        elif regime == "maximal_frozen":
            experiment_path = PAIR_EXPERIMENTS[preset]
        else:
            allowed = "maximal_frozen or lora" if preset.endswith("_no_text") else "maximal_frozen"
            raise ValueError(f"{preset} requires the {allowed} regime")
        experiment = yaml.safe_load(experiment_path.read_text(encoding="utf-8"))
        expected_preset = preset.removesuffix("_tulu3").removesuffix("_no_text") + "_no_text"
        if experiment.get("preset") != expected_preset or not isinstance(experiment.get("overrides"), dict):
            raise ValueError(f"Invalid pair experiment configuration: {experiment_path}")
        merged.update(experiment["overrides"])
    if experiment_card is not None:
        experiment = yaml.safe_load(experiment_card.read_text(encoding="utf-8"))
        if not isinstance(experiment, dict) or not isinstance(experiment.get("overrides"), dict):
            raise ValueError(f"Invalid experiment card: {experiment_card}")
        if experiment.get("preset", preset) != preset:
            raise ValueError(f"Experiment card preset does not match {preset!r}: {experiment_card}")
        card_overrides = experiment["overrides"]
        if (any(not isinstance(key, str) or not key for key in card_overrides)
                or {"data.mixture_preset", "system.seed"} & card_overrides.keys()):
            raise ValueError(f"Experiment card has invalid or reserved override keys: {experiment_card}")
        merged.update(card_overrides)
    merged["data.mixture_preset"] = preset
    merged["system.seed"] = int(seed)
    cli = [f"{key}={_format_override_value(merged[key])}" for key in sorted(merged)]
    return variant_id, merged, cli


def run_preflight(
    *,
    preset: str,
    mixture_path: Path = DEFAULT_MIXTURE,
    model_preset_path: Path = REPO_ROOT / "src/conf/model/prism_olmo_1b_omnimodal.yaml",
    source_roots: dict[str, str] | None = None,
    backbone_dir: Path | None = None,
    csp_dir: Path | None = None,
) -> dict[str, Any]:
    """Offline login-node preflight gate: validates preset, tokenizer, and staged assets."""
    errors: list[str] = []
    mixture_cfg = yaml.safe_load(mixture_path.read_text(encoding="utf-8"))
    try:
        resolved = resolve_hierarchical_preset(mixture_cfg, preset)
        expanded = resolve_hierarchical_preset(mixture_cfg, preset, expand_buckets=True)
    except ValueError as exc:
        return {"ok": False, "errors": [str(exc)], "resolved_weights": {}, "expanded_weights": {}}

    model_cfg = yaml.safe_load(model_preset_path.read_text(encoding="utf-8"))
    tok_rel = model_cfg.get("tokenizer_id")
    tok_path = (REPO_ROOT / tok_rel) if tok_rel and not os.path.isabs(tok_rel) else Path(tok_rel or "")
    tok_sha: str | None = None
    if not tok_rel or not tok_path.is_dir():
        errors.append(f"Extended tokenizer directory not found: {tok_path}")
    else:
        try:
            tok_sha = _tokenizer_fingerprint(tok_path)
        except FileNotFoundError as exc:
            errors.append(str(exc))

    roots = source_roots or {}
    checked_sources: dict[str, str] = {}
    for source_id in resolved:
        root = roots.get(source_id)
        if root is not None:
            p = Path(root)
            checked_sources[source_id] = str(p)
            if not p.exists():
                errors.append(f"Source {source_id!r} root does not exist: {p}")

    if backbone_dir is not None and not Path(backbone_dir).is_dir():
        errors.append(f"Backbone snapshot directory does not exist: {backbone_dir}")
    if csp_dir is not None:
        csp_path = Path(csp_dir)
        ckpt = csp_path / "lightning_logs/version_0/checkpoints/last.ckpt"
        if not (csp_path / "config.yaml").is_file() or not ckpt.is_file():
            errors.append(f"CSP checkpoint directory incomplete: {csp_path}")

    return {
        "ok": not errors,
        "errors": errors,
        "preset": preset,
        "tokenizer_dir": str(tok_path),
        "tokenizer_sha256": tok_sha,
        "resolved_weights": resolved,
        "expanded_weights": expanded,
        "checked_sources": checked_sources,
    }


def build_run_manifest(
    *,
    preset: str,
    regime: str,
    seed: int,
    scale: str = "1b",
    experiment_card: Path | None = None,
    preflight: dict[str, Any],
    catalog_path: Path = DEFAULT_CATALOG,
    mixture_path: Path = DEFAULT_MIXTURE,
) -> dict[str, Any]:
    """Assemble a reproducible JSON run manifest with git SHA and fingerprints."""
    variant_id, overrides, cli = build_hydra_overrides(
        preset=preset,
        regime=regime,
        seed=seed,
        scale=scale,
        experiment_card=experiment_card,
        catalog_path=catalog_path,
        mixture_path=mixture_path,
    )
    return {
        "git_sha": _git_sha(),
        "catalog": str(catalog_path),
        "variant_id": variant_id,
        "scale": scale,
        "regime": regime,
        "preset": preset,
        "experiment_card": str(experiment_card.resolve()) if experiment_card is not None else None,
        "seed": int(seed),
        "tokenizer_sha256": preflight.get("tokenizer_sha256"),
        "resolved_weights": preflight.get("resolved_weights", {}),
        "expanded_weights": preflight.get("expanded_weights", {}),
        "hydra_overrides": overrides,
        "hydra_cli": cli,
        "preflight_ok": bool(preflight.get("ok", False)),
        "preflight_errors": list(preflight.get("errors", [])),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="joint_6task_tulu3")
    parser.add_argument("--regime", choices=sorted(REGIME_TO_VARIANT), default="maximal_frozen")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", default="1b")
    parser.add_argument("--experiment-card", type=Path, help="YAML card with additional Hydra overrides")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved Hydra overrides and exit")
    parser.add_argument("--preflight", action="store_true", help="Run offline preflight gate")
    parser.add_argument("--backbone-dir", type=Path, default=None)
    parser.add_argument("--csp-dir", type=Path, default=None)
    parser.add_argument("--write-manifest", type=Path, default=None)
    args = parser.parse_args(argv)

    variant_id, _, cli = build_hydra_overrides(
        preset=args.preset, regime=args.regime, seed=args.seed, scale=args.scale,
        experiment_card=args.experiment_card,
    )
    preflight = run_preflight(
        preset=args.preset, backbone_dir=args.backbone_dir, csp_dir=args.csp_dir
    )

    if args.write_manifest is not None:
        manifest = build_run_manifest(
            preset=args.preset,
            regime=args.regime,
            seed=args.seed,
            scale=args.scale,
            experiment_card=args.experiment_card,
            preflight=preflight,
        )
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.preflight and not preflight["ok"]:
        for err in preflight["errors"]:
            print(f"PREFLIGHT ERROR: {err}", file=sys.stderr)
        return 1

    if args.dry_run or args.preflight:
        print(f"variant={variant_id} preset={args.preset} preflight_ok={preflight['ok']}")
        for item in cli:
            print(f"  {item}")
        return 0

    print("Use --dry-run or --preflight (direct job submission requires an Aurora job script).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
