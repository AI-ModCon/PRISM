"""Tests for the omnimodal catalog and hierarchical source-step mixture presets."""

from collections import Counter
from pathlib import Path

import pytest
import yaml

from src.data.hierarchical_mixture import HierarchicalStepSampler, resolve_hierarchical_preset
from tools._launch_common import lookup_experiment

pytestmark = pytest.mark.unit


def _load_mixture():
    return yaml.safe_load(Path("src/conf/data/omnimodal_mixture.yaml").read_text())


def test_omnimodal_catalog_lookup_resolves_frozen_and_lora_variants():
    catalog = Path("experiments/omnimodal_training.yaml")
    _, _, frozen = lookup_experiment(catalog, "PRISM-OMNIMODAL-1B-FROZEN")
    _, _, lora = lookup_experiment(catalog, "PRISM-OMNIMODAL-1B-LORA")
    assert frozen["model"] == "prism_olmo_1b_omnimodal"
    assert frozen["training.lora_enabled"] is False
    assert lora["training.lora_enabled"] is True
    assert lora["training.lora_r"] == 32
    assert lora["training.lora_alpha"] == 64
    assert lora["training.lora_target_modules"] is None


def test_every_preset_resolves_and_preserves_alm_edit_bucket_weights():
    cfg = _load_mixture()
    for name in cfg["presets"]:
        flat = resolve_hierarchical_preset(cfg, name)
        assert sum(flat.values()) == pytest.approx(1.0)
        expanded = resolve_hierarchical_preset(cfg, name, expand_buckets=True)
        assert sum(expanded.values()) == pytest.approx(1.0)

    tulu = resolve_hierarchical_preset(cfg, "joint_6task_tulu3")
    assert tulu["text_lm"] == pytest.approx(0.10)
    assert tulu["alm_edit"] == pytest.approx(0.15)
    expanded = resolve_hierarchical_preset(cfg, "joint_6task_tulu3", expand_buckets=True)
    for bucket, weight in {
        "describe": 0.40, "property_apps": 0.40, "arxiv": 0.14, "camel": 0.04, "mascqa": 0.02,
    }.items():
        assert expanded[f"alm_core/{bucket}"] == pytest.approx(0.15 * weight)
    # Within-Edit weights: atomtxt=0.40 of alm_edit (0.15) = 0.06
    assert expanded["alm_edit/atomtxt"] == pytest.approx(0.15 * 0.40)
    assert expanded["alm_edit/doping"] == pytest.approx(0.15 * 0.10)


def test_rejects_unnormalized_or_missing_sources():
    cfg = _load_mixture()
    bad = {
        "sources": cfg["sources"],
        "presets": {
            "bad_sum": {"modality_weights": {"crystal": 0.5}, "within_modality": {"crystal": {"alm_core": 1.0}}},
            "bad_src": {"modality_weights": {"crystal": 1.0}, "within_modality": {"crystal": {"missing": 1.0}}},
        },
    }
    with pytest.raises(ValueError, match="sum to 1.0"):
        resolve_hierarchical_preset(bad, "bad_sum")
    with pytest.raises(ValueError, match="Unknown source"):
        resolve_hierarchical_preset(bad, "bad_src")


@pytest.mark.parametrize(
    ("preset", "tasks"),
    [
        ("pair_crystal_tulu3", ("alm_core", "alm_edit")),
        ("pair_time_series_tulu3", ("scits_qa", "scits_forecast")),
        ("pair_dna_tulu3", ("kegg_qa", "dream_expr")),
    ],
)
def test_text_pair_presets_have_requested_weights(preset, tasks):
    weights = resolve_hierarchical_preset(_load_mixture(), preset)
    assert weights == pytest.approx({"text_lm": 0.1, tasks[0]: 0.45, tasks[1]: 0.45})


@pytest.mark.parametrize(
    ("preset", "tasks"),
    [
        ("pair_crystal_no_text", ("alm_core", "alm_edit")),
        ("pair_time_series_no_text", ("scits_qa", "scits_forecast")),
        ("pair_dna_no_text", ("kegg_qa", "dream_expr")),
    ],
)
def test_production_pairs_train_only_scientific_tasks(preset, tasks):
    weights = resolve_hierarchical_preset(_load_mixture(), preset)
    assert weights == pytest.approx({tasks[0]: 0.5, tasks[1]: 0.5})


def test_step_sampler_frequency_and_zero_weight_exclusion():
    cfg = _load_mixture()
    weights = resolve_hierarchical_preset(cfg, "joint_6task_tulu3")
    sampler = HierarchicalStepSampler(weights, seed=123)
    counts = Counter(sampler.sample_step() for _ in range(20_000))
    for source, expected in weights.items():
        observed = counts[source] / 20_000
        assert abs(observed - expected) < 0.02

    # Zero-weight endpoint never samples excluded sources.
    single = HierarchicalStepSampler(resolve_hierarchical_preset(cfg, "single_alm_edit"), seed=7)
    assert {single.sample_step() for _ in range(500)} == {"alm_edit"}
