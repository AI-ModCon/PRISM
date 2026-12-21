"""Homogeneous-microbatch joint loader driven by HierarchicalStepSampler."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from .hierarchical_mixture import HierarchicalStepSampler


class HomogeneousJointLoader:
    """Yield synchronized homogeneous microbatches keyed by ``(modality, task)`` source.

    With ``sample_every="microbatch"`` (default), each microbatch draws a source
    from ``HierarchicalStepSampler`` (synchronized across ranks by seed) so
    every microbatch is homogeneous while a multi-microbatch optimizer step
    averages gradients across modalities/tasks. With ``sample_every="step"``,
    one source is drawn per optimizer step and reused across all
    ``grad_accum_steps`` microbatches. Every batch is tagged with ``_task_id``
    and ``_source_id``. Missing or empty enabled sources raise rather than
    silently renormalizing weights.
    """

    def __init__(
        self,
        source_loaders: Mapping[str, Iterable[dict[str, Any]]],
        weights: Mapping[str, float],
        *,
        seed: int,
        grad_accum_steps: int = 1,
        max_steps: int | None = None,
        sample_every: str = "microbatch",
    ) -> None:
        if type(grad_accum_steps) is not int or grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be a positive integer, got {grad_accum_steps!r}")
        if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
            raise ValueError(f"max_steps must be a positive integer or None, got {max_steps!r}")
        if sample_every not in ("microbatch", "step"):
            raise ValueError(
                f"sample_every must be 'microbatch' or 'step', got {sample_every!r}"
            )
        self.sampler = HierarchicalStepSampler(weights, seed=seed)
        missing = [s for s in self.sampler.sources if s not in source_loaders]
        if missing:
            raise ValueError(f"Missing dataloader(s) for enabled source(s): {sorted(missing)}")
        self.source_loaders = {s: source_loaders[s] for s in self.sampler.sources}
        self.grad_accum_steps = grad_accum_steps
        self.max_steps = max_steps
        self.sample_every = sample_every

    def __iter__(self) -> Iterator[dict[str, Any]]:
        iterators: dict[str, Iterator[dict[str, Any]]] = {
            name: iter(loader) for name, loader in self.source_loaders.items()
        }

        def _next_batch(source_key: str) -> dict[str, Any]:
            try:
                batch = next(iterators[source_key])
            except StopIteration:
                iterators[source_key] = iter(self.source_loaders[source_key])
                try:
                    batch = next(iterators[source_key])
                except StopIteration as exc:
                    raise ValueError(f"Enabled source {source_key!r} produced zero batches") from exc
            if not isinstance(batch, dict):
                raise TypeError(f"Source {source_key!r} must yield dict batches")
            tagged = dict(batch)
            tagged["_source_id"] = source_key
            tagged["_task_id"] = source_key.split("/", 1)[0]
            return tagged

        step = 0
        while self.max_steps is None or step < self.max_steps:
            if self.sample_every == "step":
                source_key = self.sampler.sample_step()
                for _ in range(self.grad_accum_steps):
                    yield _next_batch(source_key)
            else:
                for _ in range(self.grad_accum_steps):
                    yield _next_batch(self.sampler.sample_step())
            step += 1
