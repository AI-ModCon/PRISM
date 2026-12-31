"""Unit tests for per-source exposure and compute accounting."""

from __future__ import annotations

import json

import pytest

from src.utils.exposure import ExposureTracker

pytestmark = pytest.mark.unit


def test_exposure_tracker_accumulates_sources_compute_and_offline_cache(tmp_path):
    tracker = ExposureTracker(nodes=1, devices_per_node=6)
    tracker.record_step(
        "alm_core",
        samples=4,
        supervised_text_tokens=320,
        modality_tokens=64,
        wall_seconds=18.0,
        llm_flops=1.5e12,
    )
    tracker.record_step(
        "alm_edit",
        samples=4,
        modality_tokens=48,
        crystals_generated=4,
        mattergen_denoiser_passes=4,
        wall_seconds=36.0,
        llm_flops=1.2e12,
        mattergen_flops=0.8e12,
    )
    tracker.record_step(
        "scits_forecast",
        samples=4,
        modality_tokens=100,
        numeric_targets=96 * 4,
        wall_seconds=6.0,
        llm_flops=0.5e12,
    )
    tracker.set_offline_orb_cache_cost(
        device_hours=3.1, structures_cached=1_815_752, shards=185
    )

    summary = tracker.summary()
    assert summary["totals"]["steps"] == 3
    assert summary["totals"]["samples"] == 12
    assert summary["totals"]["supervised_text_tokens"] == 320
    assert summary["totals"]["modality_tokens"] == 212
    assert summary["totals"]["numeric_targets"] == 384
    assert summary["totals"]["crystals_generated"] == 4
    assert summary["totals"]["mattergen_denoiser_passes"] == 4
    assert summary["realized_step_fractions"]["alm_edit"] == pytest.approx(1 / 3)
    # 1 node * 6 devices * 60s / 3600s = 0.1 device-hours
    assert summary["compute"]["device_hours"] == pytest.approx(0.1)
    assert summary["compute"]["total_online_flops"] == pytest.approx(4.0e12)
    assert summary["offline_orb_cache"]["structures_cached"] == 1_815_752

    tracker.append_to_perf_log(tmp_path, step=3)
    lines = (tmp_path / "perf.jsonl").read_text().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["event"] == "exposure_summary"
    assert logged["step"] == 3
    assert logged["per_source"]["alm_edit"]["crystals_generated"] == 4

    manifest_path = tmp_path / "run_manifest.json"
    manifest_path.write_text(json.dumps({"variant_id": "PRISM-OMNIMODAL-1B-LORA"}))
    updated = tracker.update_run_manifest(manifest_path)
    assert updated["variant_id"] == "PRISM-OMNIMODAL-1B-LORA"
    assert updated["exposure"]["compute"]["device_hours"] == pytest.approx(0.1)


def test_exposure_tracker_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="nodes"):
        ExposureTracker(nodes=0)
    tracker = ExposureTracker()
    with pytest.raises(ValueError, match="samples"):
        tracker.record_step("text_lm", samples=-1)
    with pytest.raises(ValueError, match="wall_seconds"):
        tracker.record_step("text_lm", wall_seconds=float("nan"))
