"""Hierarchical source-step mixture resolution and deterministic sampling."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping


def _validate_distribution(weights: Mapping[str, float], label: str) -> dict[str, float]:
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError(f"{label} must be a nonempty mapping of weights")
    cleaned: dict[str, float] = {}
    for key, value in weights.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{label}[{key!r}] must be a finite number, got {value!r}")
        if value < 0.0:
            raise ValueError(f"{label}[{key!r}] must be nonnegative, got {value!r}")
        cleaned[str(key)] = float(value)
    total = sum(cleaned.values())
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"{label} must sum to 1.0 (no silent renormalization); got {total}")
    return cleaned


def resolve_hierarchical_preset(
    config: Mapping, preset_name: str, *, expand_buckets: bool = False
) -> dict[str, float]:
    """Flatten a hierarchical modality -> task (and optional bucket) preset.

    Raises ``ValueError`` on unknown presets, unknown sources, modality
    mismatches, negative weights, or distributions that do not sum to 1.0.
    Zero-weight entries are excluded from the returned distribution.
    """
    sources = config.get("sources")
    presets = config.get("presets")
    if not isinstance(sources, Mapping) or not isinstance(presets, Mapping):
        raise ValueError("Mixture config must contain 'sources' and 'presets' mappings")
    if preset_name not in presets:
        raise ValueError(f"Unknown mixture preset {preset_name!r}")
    preset = presets[preset_name]
    mod_weights = _validate_distribution(
        preset.get("modality_weights"), f"preset[{preset_name!r}].modality_weights"
    )
    within = preset.get("within_modality")
    if not isinstance(within, Mapping):
        raise ValueError(f"preset[{preset_name!r}] missing 'within_modality' mapping")

    resolved: dict[str, float] = {}
    for modality, mod_prob in mod_weights.items():
        if mod_prob == 0.0:
            continue
        if modality not in within:
            raise ValueError(
                f"preset[{preset_name!r}] missing within_modality weights for {modality!r}"
            )
        task_weights = _validate_distribution(
            within[modality], f"preset[{preset_name!r}].within_modality[{modality!r}]"
        )
        for source_id, task_prob in task_weights.items():
            if source_id not in sources:
                raise ValueError(f"Unknown source {source_id!r} in preset {preset_name!r}")
            if sources[source_id].get("modality") != modality:
                raise ValueError(
                    f"Source {source_id!r} belongs to modality "
                    f"{sources[source_id].get('modality')!r}, not {modality!r}"
                )
            if task_prob == 0.0:
                continue
            source_prob = mod_prob * task_prob
            buckets = sources[source_id].get("buckets")
            if expand_buckets and buckets is not None:
                bucket_weights = _validate_distribution(
                    buckets, f"sources[{source_id!r}].buckets"
                )
                for bucket_name, bucket_prob in bucket_weights.items():
                    if bucket_prob == 0.0:
                        continue
                    resolved[f"{source_id}/{bucket_name}"] = source_prob * bucket_prob
            else:
                resolved[source_id] = source_prob

    if not math.isclose(sum(resolved.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Resolved preset {preset_name!r} probabilities do not sum to 1.0")
    return resolved


class HierarchicalStepSampler:
    """Deterministic per-step source sampler synchronized across ranks by seed."""

    def __init__(self, weights: Mapping[str, float], seed: int):
        cleaned = _validate_distribution(weights, "step_sampler.weights")
        self.sources = [k for k, v in cleaned.items() if v > 0.0]
        self.weights = [cleaned[k] for k in self.sources]
        if not self.sources:
            raise ValueError("At least one source must have positive weight")
        self._rng = random.Random(seed)

    def sample_step(self) -> str:
        return self._rng.choices(self.sources, weights=self.weights, k=1)[0]
