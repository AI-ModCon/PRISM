"""Unit tests for the omnimodal launcher, preflight gate, and run manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from applications.omnimodal.launch_omnimodal import (
    build_hydra_overrides,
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
    assert overrides["system.seed"] == 7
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


@pytest.mark.parametrize("preset", [
    "single_alm_core", "single_alm_edit", "single_scits_qa",
    "single_scits_forecast", "single_kegg_qa", "single_dream_expr",
])
@pytest.mark.parametrize("regime", ["maximal_frozen", "lora"])
def test_single_task_1k_protocol_is_opt_in(preset, regime):
    from hydra import compose, initialize_config_dir

    _, default, _ = build_hydra_overrides(preset=preset, regime=regime, seed=42)
    _, overrides, cli = build_hydra_overrides(
        preset=preset, regime=regime, seed=42,
        experiment_card=Path("experiments/omnimodal_single_task.yaml"),
    )
    assert default["training.max_steps"] == 5000
    assert overrides["training.max_steps"] == 1000
    assert overrides["training.eval_every_n_steps"] == 250
    assert overrides["training.save_every_n_steps"] == 250
    assert overrides["training.omnimodal_validation"] is True
    assert overrides["training.lora_enabled"] is (regime == "lora")
    with initialize_config_dir(version_base=None, config_dir=str(Path("src/conf").resolve())):
        cfg = compose(config_name="config", overrides=cli)
    assert cfg.data.mixture_preset == preset
    assert cfg.data.kegg_validation_root


def test_experiment_card_can_override_pair_defaults_and_support_smoke(tmp_path):
    card = tmp_path / "custom.yaml"
    card.write_text("overrides:\n  training.max_steps: 123\n")
    _, pair, _ = build_hydra_overrides(
        preset="pair_crystal_no_text", regime="lora", seed=42, experiment_card=card,
    )
    _, smoke, _ = build_hydra_overrides(
        preset="single_alm_core", regime="smoke", seed=42, experiment_card=card,
    )
    assert pair["training.max_steps"] == smoke["training.max_steps"] == 123


@pytest.mark.parametrize("contents", [
    "overrides: []\n",
    "overrides:\n  data.mixture_preset: single_alm_core\n",
    "overrides:\n  system.seed: 4\n",
    "preset: single_alm_edit\noverrides: {}\n",
])
def test_experiment_card_rejects_invalid_or_conflicting_content(tmp_path, contents):
    card = tmp_path / "invalid.yaml"
    card.write_text(contents)
    with pytest.raises(ValueError, match="Experiment card|experiment card"):
        build_hydra_overrides(preset="single_alm_core", regime="lora", seed=42, experiment_card=card)


@pytest.mark.parametrize("preset", [
    "pair_crystal_no_text", "pair_time_series_no_text", "pair_dna_no_text",
    "pair_crystal_tulu3", "pair_time_series_tulu3", "pair_dna_tulu3",
])
def test_production_pair_overrides_use_frozen_1000_step_budget(preset):
    from hydra import compose, initialize_config_dir

    _, overrides, _ = build_hydra_overrides(preset=preset, regime="maximal_frozen", seed=42)
    assert overrides["data.mixture_preset"] == preset
    assert overrides["training.max_steps"] == 1000
    assert overrides["training.eval_every_n_steps"] == 250
    assert overrides["training.save_every_n_steps"] == 250
    assert overrides["training.omnimodal_validation"] is True
    assert overrides["training.freeze_llm"] is True
    assert overrides["training.lora_enabled"] is False
    _, _, cli = build_hydra_overrides(preset=preset, regime="maximal_frozen", seed=42)
    with initialize_config_dir(version_base=None, config_dir=str(Path("src/conf").resolve())):
        cfg = compose(config_name="config", overrides=cli)
    assert cfg.training.max_steps == 1000
    assert cfg.training.omnimodal_validation is True
    assert cfg.data.mixture_preset == preset
    if preset.endswith("_tulu3"):
        with pytest.raises(ValueError, match="requires the maximal_frozen regime"):
            build_hydra_overrides(preset=preset, regime="lora", seed=42)


@pytest.mark.parametrize(("preset", "tasks"), [
    ("pair_crystal_no_text", ("alm_core", "alm_edit")),
    ("pair_time_series_no_text", ("scits_qa", "scits_forecast")),
    ("pair_dna_no_text", ("kegg_qa", "dream_expr")),
])
def test_lora_pair_experiments_keep_training_and_validation_protocol(preset, tasks):
    from pathlib import Path

    import yaml
    from hydra import compose, initialize_config_dir
    from src.data.hierarchical_mixture import resolve_hierarchical_preset

    experiment_path = Path("experiments") / f"omnimodal_{preset.removesuffix('_no_text')}_lora.yaml"
    experiment = yaml.safe_load(experiment_path.read_text())
    assert experiment["overrides"]["training.lora_enabled"] is True

    variant, overrides, cli = build_hydra_overrides(preset=preset, regime="lora", seed=42)
    assert variant == "PRISM-OMNIMODAL-1B-LORA"
    assert overrides["training.max_steps"] == 1000
    assert overrides["training.eval_every_n_steps"] == 250
    assert overrides["training.save_every_n_steps"] == 250
    assert overrides["training.omnimodal_validation"] is True
    assert overrides["training.freeze_llm"] is True
    assert overrides["training.lora_enabled"] is True
    assert overrides["training.lora_r"] == 32
    assert overrides["training.lora_alpha"] == 64
    assert overrides["training.lora_dropout"] == 0.05
    assert overrides["training.lora_target_modules"] is None
    with initialize_config_dir(version_base=None, config_dir=str(Path("src/conf").resolve())):
        cfg = compose(config_name="config", overrides=cli)
    mixture = yaml.safe_load(Path(cfg.data.mixture_config).read_text())
    assert resolve_hierarchical_preset(mixture, cfg.data.mixture_preset) == pytest.approx(
        {tasks[0]: 0.5, tasks[1]: 0.5}
    )
    assert cfg.training.omnimodal_validation is True
    with pytest.raises(ValueError, match="requires the maximal_frozen or lora regime"):
        build_hydra_overrides(preset=preset, regime="smoke", seed=42)


def test_cli_dry_run_writes_run_manifest(tmp_path, capsys):
    manifest_path = tmp_path / "run_manifest.json"
    card = tmp_path / "custom.yaml"
    card.write_text("overrides:\n  training.max_steps: 123\n")
    rc = main([
        "--preset", "joint_6task_tulu3",
        "--regime", "lora",
        "--seed", "99",
        "--dry-run",
        "--experiment-card", str(card),
        "--write-manifest", str(manifest_path),
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "variant=PRISM-OMNIMODAL-1B-LORA" in captured
    manifest = json.loads(manifest_path.read_text())
    assert manifest["variant_id"] == "PRISM-OMNIMODAL-1B-LORA"
    assert manifest["seed"] == 99
    assert manifest["experiment_card"] == str(card.resolve())
    assert manifest["hydra_overrides"]["training.max_steps"] == 123
    assert "training.max_steps=123" in manifest["hydra_cli"]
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


@pytest.mark.parametrize(
    ("mpi_env", "expected"),
    [
        ({"PALS_RANKID": "3", "PALS_LOCAL_RANKID": "3", "PALS_LOCAL_SIZE": "6"}, (3, 6, 3, 6)),
        ({"PMI_RANK": "1", "PMI_SIZE": "2", "MPI_LOCALRANKID": "1", "MPI_LOCALNRANKS": "2"}, (1, 2, 1, 2)),
    ],
)
def test_aurora_rank_wrapper_maps_mpi_environment(mpi_env, expected):
    import os
    import subprocess

    env = {"PATH": os.environ["PATH"], "NUM_XPUS": "6", **mpi_env}
    result = subprocess.run(
        ["bash", "applications/omnimodal/launch_aurora_rank.sh", "bash", "-c",
         'printf "%s %s %s %s" "$RANK" "$WORLD_SIZE" "$LOCAL_RANK" "$LOCAL_WORLD_SIZE"'],
        env=env, capture_output=True, text=True, check=True,
    )
    assert tuple(map(int, result.stdout.split())) == expected


def test_aurora_rank_wrapper_rejects_missing_rank():
    import os
    import subprocess

    result = subprocess.run(
        ["bash", "applications/omnimodal/launch_aurora_rank.sh", "true"],
        env={"PATH": os.environ["PATH"], "NUM_XPUS": "2"},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "did not supply rank" in result.stderr


def test_aurora_launcher_forwards_runtime_settings(tmp_path):
    import os
    import subprocess

    python = tmp_path / "python"
    python.write_text(
        """#!/bin/bash
case "$1" in
  applications/omnimodal/launch_omnimodal.py)
    printf '%s\\n' "$@" > "$ARGS_FILE"
    while [ "$1" != "--write-manifest" ]; do shift; done
    printf '{"hydra_cli": []}' > "$2" ;;
  -c) ;;
  src/train.py)
    printf '%s\\n' "$FI_PROVIDER" "$RANK" "$WORLD_SIZE" "$LOCAL_RANK" "$@" > "$AUDIT_FILE" ;;
  *) exit 1 ;;
esac
""",
        encoding="utf-8",
    )
    mpi = tmp_path / "mpiexec"
    mpi.write_text(
        """#!/bin/bash
shift 4
export PALS_RANKID=0 PALS_LOCAL_RANKID=0 PALS_LOCAL_SIZE=2
exec "$@"
""",
        encoding="utf-8",
    )
    python.chmod(0o755)
    mpi.chmod(0o755)
    audit = tmp_path / "launch.txt"
    env = {
        **os.environ,
        "PRISM_PYTHON": str(python), "PRISM_MPIEXEC": str(mpi),
        "PRISM_FI_PROVIDER": "test-provider", "WANDB_MODE": "offline",
        "NUM_XPUS": "2", "RUN_DIR": str(tmp_path / "run"), "AUDIT_FILE": str(audit),
        "PRISM_EXPERIMENT_CARD": str(tmp_path / "card with spaces.yaml"),
        "ARGS_FILE": str(tmp_path / "launcher-args"),
    }
    for key in ("PMI_RANK", "PMI_SIZE", "MPI_LOCALRANKID", "PALS_SIZE"):
        env.pop(key, None)
    subprocess.run(
        ["bash", "applications/omnimodal/submit_omnimodal_aurora.sh"],
        env=env, capture_output=True, text=True, check=True,
    )
    lines = audit.read_text(encoding="utf-8").splitlines()
    assert lines[:4] == ["test-provider", "0", "2", "0"]
    assert "wandb.mode=offline" in lines
    args = (tmp_path / "launcher-args").read_text().splitlines()
    assert args[args.index("--experiment-card") + 1] == str(tmp_path / "card with spaces.yaml")
