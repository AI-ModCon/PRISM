"""Per-source exposure and compute accounting for omnimodal training."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .perf_log import log_perf_record


@dataclass
class SourceExposure:
    """Cumulative realized exposure counters for one (modality, task) source."""

    steps: int = 0
    samples: int = 0
    supervised_text_tokens: int = 0
    modality_tokens: int = 0
    numeric_targets: int = 0
    crystals_generated: int = 0
    mattergen_denoiser_passes: int = 0

    def add(
        self,
        *,
        steps: int = 0,
        samples: int = 0,
        supervised_text_tokens: int = 0,
        modality_tokens: int = 0,
        numeric_targets: int = 0,
        crystals_generated: int = 0,
        mattergen_denoiser_passes: int = 0,
    ) -> None:
        for name, val in (
            ("steps", steps),
            ("samples", samples),
            ("supervised_text_tokens", supervised_text_tokens),
            ("modality_tokens", modality_tokens),
            ("numeric_targets", numeric_targets),
            ("crystals_generated", crystals_generated),
            ("mattergen_denoiser_passes", mattergen_denoiser_passes),
        ):
            if type(val) is not int or val < 0:
                raise ValueError(f"{name} must be a nonnegative integer, got {val!r}")
        self.steps += steps
        self.samples += samples
        self.supervised_text_tokens += supervised_text_tokens
        self.modality_tokens += modality_tokens
        self.numeric_targets += numeric_targets
        self.crystals_generated += crystals_generated
        self.mattergen_denoiser_passes += mattergen_denoiser_passes


class ExposureTracker:
    """Track per-source exposure, online compute, and separate offline cache cost.

    Records per-source steps, samples, supervised text tokens, modality tokens,
    numeric target elements, crystals generated, and MatterGen denoiser passes,
    alongside online device-hours (``nodes * devices_per_node * wall_seconds / 3600``)
    and estimated FLOPs. Offline OrbV3 cache generation cost is tracked in its
    own section so it is never conflated with online training compute.
    """

    def __init__(
        self,
        *,
        nodes: int = 1,
        devices_per_node: int = 6,
    ) -> None:
        if type(nodes) is not int or nodes < 1:
            raise ValueError(f"nodes must be a positive integer, got {nodes!r}")
        if type(devices_per_node) is not int or devices_per_node < 1:
            raise ValueError(
                f"devices_per_node must be a positive integer, got {devices_per_node!r}"
            )
        self.nodes = nodes
        self.devices_per_node = devices_per_node
        self._sources: dict[str, SourceExposure] = {}
        self.wall_seconds: float = 0.0
        self.llm_flops: float = 0.0
        self.mattergen_flops: float = 0.0
        self.offline_orb_cache: dict[str, Any] = {
            "device_hours": 0.0,
            "structures_cached": 0,
            "shards": 0,
        }

    def record_step(
        self,
        source_id: str,
        *,
        steps: int = 1,
        samples: int = 0,
        supervised_text_tokens: int = 0,
        modality_tokens: int = 0,
        numeric_targets: int = 0,
        crystals_generated: int = 0,
        mattergen_denoiser_passes: int = 0,
        wall_seconds: float = 0.0,
        llm_flops: float = 0.0,
        mattergen_flops: float = 0.0,
    ) -> None:
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id must be a nonempty string")
        for name, val in (
            ("wall_seconds", wall_seconds),
            ("llm_flops", llm_flops),
            ("mattergen_flops", mattergen_flops),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be a finite nonnegative number, got {val!r}")
        entry = self._sources.setdefault(source_id, SourceExposure())
        entry.add(
            steps=steps,
            samples=samples,
            supervised_text_tokens=supervised_text_tokens,
            modality_tokens=modality_tokens,
            numeric_targets=numeric_targets,
            crystals_generated=crystals_generated,
            mattergen_denoiser_passes=mattergen_denoiser_passes,
        )
        self.wall_seconds += float(wall_seconds)
        self.llm_flops += float(llm_flops)
        self.mattergen_flops += float(mattergen_flops)

    def set_offline_orb_cache_cost(
        self, *, device_hours: float, structures_cached: int, shards: int
    ) -> None:
        if (
            isinstance(device_hours, bool)
            or not isinstance(device_hours, (int, float))
            or not math.isfinite(device_hours)
            or device_hours < 0
        ):
            raise ValueError("device_hours must be a finite nonnegative number")
        if type(structures_cached) is not int or structures_cached < 0:
            raise ValueError("structures_cached must be a nonnegative integer")
        if type(shards) is not int or shards < 0:
            raise ValueError("shards must be a nonnegative integer")
        self.offline_orb_cache = {
            "device_hours": float(device_hours),
            "structures_cached": structures_cached,
            "shards": shards,
        }

    @property
    def device_hours(self) -> float:
        return (self.nodes * self.devices_per_node * self.wall_seconds) / 3600.0

    def summary(self) -> dict[str, Any]:
        per_source = {k: asdict(v) for k, v in sorted(self._sources.items())}
        total_steps = sum(v.steps for v in self._sources.values())
        realized_fractions = (
            {k: v.steps / total_steps for k, v in sorted(self._sources.items())}
            if total_steps > 0
            else {}
        )
        return {
            "event": "exposure_summary",
            "per_source": per_source,
            "realized_step_fractions": realized_fractions,
            "totals": {
                "steps": total_steps,
                "samples": sum(v.samples for v in self._sources.values()),
                "supervised_text_tokens": sum(
                    v.supervised_text_tokens for v in self._sources.values()
                ),
                "modality_tokens": sum(v.modality_tokens for v in self._sources.values()),
                "numeric_targets": sum(v.numeric_targets for v in self._sources.values()),
                "crystals_generated": sum(v.crystals_generated for v in self._sources.values()),
                "mattergen_denoiser_passes": sum(
                    v.mattergen_denoiser_passes for v in self._sources.values()
                ),
            },
            "compute": {
                "nodes": self.nodes,
                "devices_per_node": self.devices_per_node,
                "wall_seconds": self.wall_seconds,
                "device_hours": self.device_hours,
                "llm_flops": self.llm_flops,
                "mattergen_flops": self.mattergen_flops,
                "total_online_flops": self.llm_flops + self.mattergen_flops,
            },
            "offline_orb_cache": dict(self.offline_orb_cache),
        }

    def append_to_perf_log(self, output_dir: str | Path | None, *, step: int | None = None) -> None:
        record = self.summary()
        if step is not None:
            record["step"] = step
        log_perf_record(output_dir, record)

    def update_run_manifest(self, manifest_path: str | Path) -> dict[str, Any]:
        """Merge the exposure summary into an existing JSON run manifest."""
        path = Path(manifest_path)
        manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        manifest["exposure"] = self.summary()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
