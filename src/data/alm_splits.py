"""Deterministic light-dedup and train/eval split-hygiene helpers for ALM data."""

from __future__ import annotations

import hashlib
import heapq
import json
from collections.abc import Iterable, Mapping


def _blake64(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=8).digest()


def structure_fingerprint(struct: Mapping | None) -> bytes | None:
    """Return a light structural fingerprint for an ``atoms_struct`` mapping."""
    if not isinstance(struct, Mapping):
        return None
    elems = struct.get("elements")
    lat = struct.get("lattice_mat")
    coords = struct.get("coords")
    if not isinstance(elems, list) or not elems or lat is None or coords is None:
        return None
    try:
        lat_r = [[round(float(x), 3) for x in row] for row in lat]
        coords_r = [[round(float(x), 3) for x in row] for row in coords[:8]]
    except (TypeError, ValueError):
        return None
    payload = json.dumps([len(elems), elems[:16], lat_r, coords_r], separators=(",", ":"))
    return _blake64(payload)


def select_deterministic_eval_keys(keys: Iterable[str], eval_count: int) -> set[str]:
    """Select exactly ``eval_count`` unique keys deterministically by blake2b hash.

    Used to hold out reproducible eval sets for sources without an upstream
    eval split (e.g. 500 rows per GPT-Narratives parquet or 500 target
    structures for ``csp``/``describe``).
    """
    if type(eval_count) is not int or eval_count < 1:
        raise ValueError(f"eval_count must be a positive integer, got {eval_count!r}")
    unique = set(keys)
    if len(unique) < eval_count:
        raise ValueError(
            f"Cannot select {eval_count} eval keys from only {len(unique)} unique keys"
        )
    chosen = heapq.nsmallest(eval_count, unique, key=lambda k: (_blake64(k), k))
    return set(chosen)


def select_narrative_eval_indices(source_counts: Mapping[str, int], eval_count: int = 500) -> dict[str, set[int]]:
    """Select a reproducible held-out set from each staged narrative source."""
    if not isinstance(source_counts, Mapping) or not source_counts:
        raise ValueError("Narrative source counts must be a nonempty mapping")
    if type(eval_count) is not int or eval_count < 1:
        raise ValueError("eval_count must be a positive integer")
    result = {}
    for source, count in sorted(source_counts.items()):
        if not isinstance(source, str) or not source or type(count) is not int or count < eval_count:
            raise ValueError(f"Invalid narrative source or sample count: {source!r}, {count!r}")
        result[source] = set(heapq.nsmallest(
            eval_count,
            range(count),
            key=lambda index: (_blake64(f"{source}:{index}"), f"{source}:{index}"),
        ))
    return result


class EditSplitFilter:
    """Enforce ALM Edit train/eval hygiene and within-train ``row_id`` dedup.

    Rejects any training record whose ``row_id`` or target structure
    fingerprint overlaps the held-out eval set, and drops duplicate ``row_id``s
    within train. Does not filter reasoning traces.
    """

    def __init__(
        self,
        *,
        eval_row_ids: Iterable[str] = (),
        eval_target_fingerprints: Iterable[bytes] = (),
    ) -> None:
        self.eval_row_ids = {str(rid) for rid in eval_row_ids}
        self.eval_target_fingerprints = set(eval_target_fingerprints)
        self._seen_train_row_ids: set[str] = set()
        self.stats = {
            "kept": 0,
            "dropped_eval_row_id": 0,
            "dropped_eval_target": 0,
            "dropped_train_dup": 0,
        }

    def reset_epoch(self) -> None:
        """Clear within-train dedup state so finite datasets can replay across epochs."""
        self._seen_train_row_ids.clear()

    def keep_train(self, record: Mapping) -> bool:
        """Return True iff ``record`` is clean and non-duplicate for training."""
        rid = str(record.get("row_id", ""))
        if rid and rid in self.eval_row_ids:
            self.stats["dropped_eval_row_id"] += 1
            return False
        fp = structure_fingerprint(record.get("atoms_struct"))
        if fp is not None and fp in self.eval_target_fingerprints:
            self.stats["dropped_eval_target"] += 1
            return False
        if rid:
            if rid in self._seen_train_row_ids:
                self.stats["dropped_train_dup"] += 1
                return False
            self._seen_train_row_ids.add(rid)
        self.stats["kept"] += 1
        return True


class TextDedupFilter:
    """Exact-key light deduplicator for ALM text buckets."""

    def __init__(self, kind: str) -> None:
        if kind not in ("camel", "arxiv", "mascqa"):
            raise ValueError(f"Unsupported text bucket kind {kind!r}")
        self.kind = kind
        self._seen: set[bytes] = set()
        self.kept = 0
        self.dropped = 0

    def keep(self, record: Mapping) -> bool:
        if self.kind == "camel":
            key = f"{record.get('message_1', '')}\0{record.get('message_2', '')}"
        elif self.kind == "arxiv":
            key = f"{record.get('title', '')}\0{record.get('abstract', '')}"
        else:
            key = f"{record.get('question', '')}\0{record.get('answer', '')}"
        digest = _blake64(key)
        if digest in self._seen:
            self.dropped += 1
            return False
        self._seen.add(digest)
        self.kept += 1
        return True
