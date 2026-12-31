import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from applications.omnimodal.eval_pair import build_commands, main, verify_results


@pytest.mark.parametrize(("pair", "expected"), [
    ("time_series", ("eval_scits_joint", "eval_scits_numerical")),
    ("dna", ("eval_kegg_aurora", "eval_dream")),
    ("crystal", ("eval_alm_property", "generate_alm_bench", "score_alm_bench")),
])
def test_pair_evaluation_commands_cover_both_tasks(pair, expected, tmp_path):
    data = SimpleNamespace(
        alm_root="/alm", alm_orb_cache="/cache", scits_root="/scits",
        kegg_validation_root="/kegg-val", kegg_root="/kegg", dream_root="/dream",
    )
    commands = build_commands(pair, tmp_path / "checkpoint", tmp_path / "config",
                              tmp_path, data, "/scorer/python", "/potential")
    assert all(any(name in arg for command in commands for arg in command) for name in expected)
    if pair == "crystal":
        generations = [command for command in commands if "applications.omnimodal.generate_alm_bench" in command]
        assert len(generations) == 4
        assert all(command[command.index("--rows-per-cell") + 1] == "8" for command in generations)
        assert all(command[command.index("--num-samples") + 1] == "8" for command in generations)


def test_post_training_evaluation_requires_exact_final_step(tmp_path):
    checkpoint = tmp_path / "checkpoints/step_final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "training_state.json").write_text(json.dumps({"step": 999}))
    with pytest.raises(ValueError, match="1,000-step"):
        main(["--pair", "dna", "--run-dir", str(tmp_path)])
    assert not (tmp_path / "evaluation").exists()


def test_post_training_failure_does_not_mark_evaluation_complete(tmp_path, monkeypatch):
    import applications.omnimodal.eval_pair as evaluator

    checkpoint = tmp_path / "checkpoints/step_final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "training_state.json").write_text(json.dumps({"step": 1000}))
    (checkpoint / "model.safetensors").touch()
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra/config.yaml").write_text(
        "data:\n  mixture_preset: pair_dna_no_text\n"
    )
    monkeypatch.setattr(evaluator.torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(evaluator, "build_commands", lambda *args: [["failed"]])

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(evaluator.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        main(["--pair", "dna", "--run-dir", str(tmp_path)])
    assert not (tmp_path / "evaluation/complete.json").exists()


def test_crystal_results_require_all_nine_cells_with_expected_denominators(tmp_path):
    (tmp_path / "alm-core.json").write_text(json.dumps({
        "complete": True, "metrics": {"valid_predictions": 1},
    }))
    table = {"all_cells_present": True, "cells": {str(i): {"expected": 64} for i in range(9)}}
    path = tmp_path / "alm-edit-table3.json"
    path.write_text(json.dumps(table))
    verify_results("crystal", tmp_path)
    table["cells"]["0"]["expected"] = 63
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="eight rows and eight candidates"):
        verify_results("crystal", tmp_path)


@pytest.mark.parametrize(("pair", "outputs"), [
    ("time_series", {
        "scits-qa.json": {"selection": {"evaluated": 1}},
        "scits-numerical.json": {
            "complete": True,
            "tasks": {"forecasting": {"samples_evaluated": 1},
                      "imputation": {"samples_evaluated": 1}},
        },
    }),
    ("dna", {
        "kegg.json": {"complete": True, "n": 1},
        "dream.json": {"complete": True, "count": 1},
    }),
])
def test_pair_results_reject_incomplete_evaluations(tmp_path, pair, outputs):
    for name, result in outputs.items():
        (tmp_path / name).write_text(json.dumps(result))
    verify_results(pair, tmp_path)
    name = "scits-numerical.json" if pair == "time_series" else "dream.json"
    outputs[name]["complete"] = False
    (tmp_path / name).write_text(json.dumps(outputs[name]))
    with pytest.raises(ValueError, match="Incomplete evaluation"):
        verify_results(pair, tmp_path)


@pytest.mark.parametrize("name", [
    "launch_pair_crystal.sh", "launch_pair_time_series.sh", "launch_pair_dna.sh",
    "submit_pair_workflow.sh", "submit_pair_eval.sh",
])
def test_workflow_scripts_have_valid_shell_syntax(name):
    root = Path("applications/omnimodal")
    subprocess.run(["bash", "-n", str(root / name)], check=True)


def test_launch_submits_training_then_dependent_evaluation(tmp_path, monkeypatch):
    qsub = tmp_path / "qsub"
    qsub.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$AUDIT"\necho 123.pbs\n')
    qsub.chmod(0o755)
    audit = tmp_path / "audit"
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("AUDIT", str(audit))
    monkeypatch.setenv("PRISM_PROJECT", "test-project")
    monkeypatch.setenv("RUN_DIR", str(tmp_path / "run"))
    subprocess.run(["bash", "applications/omnimodal/launch_pair_dna.sh"], check=True)
    calls = audit.read_text().splitlines()
    assert len(calls) == 2
    assert "PRESET=pair_dna_no_text" in calls[0]
    assert "depend=afterok:123.pbs" in calls[1]
    assert "PAIR=dna" in calls[1]
