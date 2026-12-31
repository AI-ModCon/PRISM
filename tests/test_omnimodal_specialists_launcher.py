"""Unit tests for single-task PRISM specialist and 2-task baseline launch scripts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from applications.omnimodal.launch_specialists import (
    SINGLE_TASK_PRESETS,
    TWO_TASK_PRESETS,
    build_specialist_cells,
    main,
)
from src.data.hierarchical_mixture import resolve_hierarchical_preset

pytestmark = pytest.mark.unit


def test_two_task_presets_resolve_and_expand_alm_edit_buckets():
    cfg = yaml.safe_load(Path("src/conf/data/omnimodal_mixture.yaml").read_text())
    crystal = resolve_hierarchical_preset(cfg, "pair_crystal")
    assert crystal == {"alm_core": pytest.approx(0.5), "alm_edit": pytest.approx(0.5)}
    crystal_expanded = resolve_hierarchical_preset(cfg, "pair_crystal", expand_buckets=True)
    assert crystal_expanded["alm_core/describe"] == pytest.approx(0.5 * 0.40)
    assert crystal_expanded["alm_core/property_apps"] == pytest.approx(0.5 * 0.40)
    assert crystal_expanded["alm_core/mascqa"] == pytest.approx(0.5 * 0.02)
    assert crystal_expanded["alm_edit/atomtxt"] == pytest.approx(0.5 * 0.40)
    assert crystal_expanded["alm_edit/doping"] == pytest.approx(0.5 * 0.10)
    assert sum(crystal_expanded.values()) == pytest.approx(1.0)

    ts = resolve_hierarchical_preset(cfg, "pair_time_series")
    assert ts == {"scits_qa": pytest.approx(0.5), "scits_forecast": pytest.approx(0.5)}

    dna = resolve_hierarchical_preset(cfg, "pair_dna")
    assert dna == {"kegg_qa": pytest.approx(0.5), "dream_expr": pytest.approx(0.5)}


def test_build_specialist_cells_counts_and_unique_tags():
    single_cells = build_specialist_cells(
        presets=list(SINGLE_TASK_PRESETS),
        regimes=["maximal_frozen"],
        seeds=[42],
        project="ModCon",
    )
    assert len(single_cells) == 6
    assert len({c["run_tag"] for c in single_cells}) == 6
    assert all("-A" in c["command"] and "ModCon" in c["command"] for c in single_cells)

    two_cells = build_specialist_cells(
        presets=list(TWO_TASK_PRESETS),
        regimes=["maximal_frozen", "lora"],
        seeds=[42, 43],
    )
    assert len(two_cells) == 12
    assert len({c["run_tag"] for c in two_cells}) == 12
    assert {c["variant_id"] for c in two_cells} == {
        "PRISM-OMNIMODAL-1B-FROZEN",
        "PRISM-OMNIMODAL-1B-LORA",
    }


def test_cli_dry_run_writes_all_nine_specialist_and_two_task_manifests(tmp_path, capsys):
    rc = main([
        "--group", "all",
        "--regimes", "maximal_frozen",
        "--seeds", "42",
        "--sweep-id", "test-sweep-01",
        "--dry-run",
        "--manifest-dir", str(tmp_path),
    ])
    assert rc == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 9
    assert all(line.startswith("qsub ") for line in lines)
    manifests = sorted(tmp_path.glob("*.json"))
    assert len(manifests) == 9
    sample = json.loads((tmp_path / "test-sweep-01-pair_crystal-maximal_frozen-s42.json").read_text())
    assert sample["preset"] == "pair_crystal"
    assert sample["preflight_ok"] is True
    assert sample["expanded_weights"]["alm_edit/atomtxt"] == pytest.approx(0.20)


def test_cli_rejects_submit_without_project_and_bad_args():
    with pytest.raises(SystemExit):
        main(["--group", "single_task", "--submit"])
    with pytest.raises(SystemExit):
        main(["--presets", "joint_6task_tulu3", "--print"])
    with pytest.raises(SystemExit):
        main(["--group", "two_task", "--seeds", "1,1", "--print"])
