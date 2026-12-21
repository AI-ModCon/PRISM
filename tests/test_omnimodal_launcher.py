"""Unit tests for the Part 1 omnimodal launcher, preflight gate, and run manifest."""

from __future__ import annotations

import json

import pytest

from applications.omnimodal.launch_part1 import (
    build_hydra_overrides,
    build_run_manifest,
    main,
    run_preflight,
)

pytestmark = pytest.mark.unit


def test_dry_run_overrides_snapshot_for_frozen_and_lora():
    variant, overrides, cli = build_hydra_overrides(
        preset="joint_6task_tulu3", regime="maximal_frozen", seed=7
    )
    assert variant == "PRISM-OMNIMODAL-1B-FROZEN"
    assert overrides["model"] == "prism_olmo_1b_omnimodal"
    assert overrides["data.mixture_preset"] == "joint_6task_tulu3"
    assert overrides["training.seed"] == 7
    assert "training.lora_enabled=false" in cli

    lora_variant, lora_overrides, lora_cli = build_hydra_overrides(
        preset="joint_6task_uniform", regime="lora", seed=11
    )
    assert lora_variant == "PRISM-OMNIMODAL-1B-LORA"
    assert lora_overrides["training.lora_r"] == 32
    assert lora_overrides["training.lora_alpha"] == 64
    assert "training.lora_target_modules=null" in lora_cli

    with pytest.raises(ValueError, match="Unsupported scale"):
        build_hydra_overrides(preset="joint_6task_tulu3", regime="lora", seed=1, scale="7b")


def test_offline_preflight_validates_tokenizer_and_flags_missing_assets(tmp_path):
    ok = run_preflight(preset="joint_6task_tulu3")
    assert ok["ok"] is True
    assert isinstance(ok["tokenizer_sha256"], str) and len(ok["tokenizer_sha256"]) == 64
    assert ok["resolved_weights"]["text_lm"] == pytest.approx(0.10)

    bad = run_preflight(
        preset="joint_6task_tulu3",
        source_roots={"text_lm": str(tmp_path / "missing_tulu")},
        backbone_dir=tmp_path / "missing_olmo",
        csp_dir=tmp_path / "missing_csp",
    )
    assert bad["ok"] is False
    assert len(bad["errors"]) == 3


def test_cli_dry_run_writes_run_manifest(tmp_path, capsys):
    manifest_path = tmp_path / "run_manifest.json"
    rc = main([
        "--preset", "joint_6task_tulu3",
        "--regime", "lora",
        "--seed", "99",
        "--dry-run",
        "--write-manifest", str(manifest_path),
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "variant=PRISM-OMNIMODAL-1B-LORA" in captured
    manifest = json.loads(manifest_path.read_text())
    assert manifest["variant_id"] == "PRISM-OMNIMODAL-1B-LORA"
    assert manifest["seed"] == 99
    assert manifest["preflight_ok"] is True
    assert len(manifest["tokenizer_sha256"]) == 64
    assert manifest["expanded_weights"]["alm_edit/atomtxt"] == pytest.approx(0.15 * 0.40)


def test_aurora_pbs_job_template_syntax_and_defaults():
    import subprocess
    from pathlib import Path

    script = Path("applications/omnimodal/submit_omnimodal_aurora.sh")
    text = script.read_text(encoding="utf-8")
    assert "#PBS -l select=1" in text
    assert "#PBS -l filesystems=home:flare" in text
    # No expired reservation defaults.
    assert "-q R" not in text and "reservation" not in text.lower() or "not hardcoded to any reservation" in text
    assert 'NUM_XPUS="${NUM_XPUS:-6}"' in text
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
