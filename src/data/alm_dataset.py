"""Finite, explicitly partitioned ALM training examples."""

import json
import tarfile
from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info

from .alm_cached_shard import iter_cached_shard
from .alm_splits import EditSplitFilter, TextDedupFilter
from .alm_tasks import (
    format_alm_arxiv,
    format_alm_camel,
    format_alm_describe,
    format_alm_edit_prompt,
    format_alm_mascqa,
    format_alm_property,
    prepare_alm_edit_target,
)


def _resolve_pairs(shard_pairs, *, cache_optional=False):
    if not isinstance(shard_pairs, (list, tuple)) or not shard_pairs:
        raise ValueError("shard_pairs must be a nonempty ordered list of source/cache pairs")
    pairs = []
    for pair in shard_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Each shard pair must contain a source tar and cache directory")
        if pair[1] is None and not cache_optional:
            raise ValueError("Each shard pair must contain a source tar and cache directory")
        cache = None if pair[1] is None else Path(pair[1]).resolve()
        pairs.append((Path(pair[0]).resolve(), cache))
    caches = [cache for _, cache in pairs if cache is not None]
    if len({source for source, _ in pairs}) != len(pairs) or len(set(caches)) != len(caches):
        raise ValueError("Source shards and caches must each be unique")
    return pairs


def _validate_rank(rank, world_size):
    if type(world_size) is not int or world_size < 1 or type(rank) is not int or not 0 <= rank < world_size:
        raise ValueError("rank must be an integer in [0, world_size)")


def _partition(pairs, rank, world_size):
    worker = get_worker_info()
    workers = worker.num_workers if worker else 1
    worker_id = worker.id if worker else 0
    partitions = world_size * workers
    if len(pairs) < partitions:
        raise ValueError(
            f"Need at least {partitions} shard pairs for {world_size} ranks "
            f"and {workers} workers per rank"
        )
    return pairs[rank * workers + worker_id::partitions]


def _iter_source_shard(source):
    """Yield records from a source-only shard, validating member names."""
    seen = set()
    with tarfile.open(source, "r") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".json"):
                raise ValueError("Unexpected ALM source shard member")
            key = member.name[:-5]
            if not key.isdecimal() or key in seen:
                raise ValueError("ALM source keys must be unique decimal strings")
            seen.add(key)
            sample = json.load(archive.extractfile(member))
            if not isinstance(sample, dict) or not isinstance(sample.get("record"), dict):
                raise ValueError(f"Invalid ALM source sample {key}")
            yield key, sample, None


class CachedALMLLM4MatDataset(IterableDataset):
    """Format verified source/cache pairs without choosing splits or task weights.

    All ranks must use the same ordered shard pairs and the same number of
    DataLoader workers. Each rank/worker receives whole, disjoint shards; the
    caller is responsible for filtering, split hygiene, and equalizing steps.
    """

    def __init__(
        self, shard_pairs, tokenizer, *, task, checkpoint_sha256,
        max_crystal_atoms, max_merged_length, rank, world_size, property_name=None,
        skip_overlength: bool = False,
    ):
        super().__init__()
        pairs = _resolve_pairs(shard_pairs)
        _validate_rank(rank, world_size)
        if task not in ("describe", "property"):
            raise ValueError("task must be 'describe' or 'property'")
        if task == "property" and (not isinstance(property_name, str) or not property_name):
            raise ValueError("property task requires an explicitly selected property_name")
        if task == "describe" and property_name is not None:
            raise ValueError("property_name is only valid for a property task")
        if not isinstance(skip_overlength, bool):
            raise ValueError("skip_overlength must be bool")
        self.shard_pairs = pairs
        self.tokenizer = tokenizer
        self.task = task
        self.checkpoint_sha256 = checkpoint_sha256
        self.max_crystal_atoms = max_crystal_atoms
        self.max_merged_length = max_merged_length
        self.rank = rank
        self.world_size = world_size
        self.property_name = property_name
        self.skip_overlength = skip_overlength

    def __iter__(self):
        kwargs = dict(
            max_crystal_atoms=self.max_crystal_atoms,
            max_merged_length=self.max_merged_length,
        )
        for source, cache in _partition(self.shard_pairs, self.rank, self.world_size):
            for key, sample, crystal in iter_cached_shard(
                source, cache, structure_field="cif_structure",
                checkpoint_sha256=self.checkpoint_sha256,
            ):
                try:
                    if self.task == "describe":
                        formatted = format_alm_describe(sample["record"], crystal, self.tokenizer, **kwargs)
                    else:
                        formatted = format_alm_property(
                            sample["record"], self.property_name, crystal, self.tokenizer, **kwargs,
                        )
                except ValueError as exc:
                    if self.skip_overlength and "exceeds max_merged_length" in str(exc):
                        continue
                    raise ValueError(f"{source} sample {key}: {exc}") from exc
                yield formatted


class ALMEditDataset(IterableDataset):
    """Prompt-only Edit examples with MatterGen-style target structures.

    Pairs with a cache directory read verified ``input_atoms_struct`` features;
    pairs whose cache is ``None`` must contain no input structures and yield an
    empty crystal so they can share batches with input-structure buckets.
    Bucket mixing, splits, and step equalization are the caller's responsibility.
    """

    def __init__(
        self, shard_pairs, tokenizer, *, checkpoint_sha256, max_crystal_atoms,
        max_merged_length, rank, world_size, skip_invalid_targets,
        split_filter: EditSplitFilter | None = None,
        allow_record_sharding: bool = False,
    ):
        super().__init__()
        pairs = _resolve_pairs(shard_pairs, cache_optional=True)
        _validate_rank(rank, world_size)
        if not isinstance(skip_invalid_targets, bool):
            raise ValueError("skip_invalid_targets must be explicitly True or False")
        if not isinstance(allow_record_sharding, bool):
            raise ValueError("allow_record_sharding must be bool")
        self.shard_pairs = pairs
        self.tokenizer = tokenizer
        self.checkpoint_sha256 = checkpoint_sha256
        self.max_crystal_atoms = max_crystal_atoms
        self.max_merged_length = max_merged_length
        self.rank = rank
        self.world_size = world_size
        self.skip_invalid_targets = skip_invalid_targets
        self.split_filter = split_filter
        self.allow_record_sharding = allow_record_sharding

    def __iter__(self):
        if self.split_filter is not None:
            self.split_filter.reset_epoch()
        worker = get_worker_info()
        workers = worker.num_workers if worker else 1
        worker_id = worker.id if worker else 0
        partitions = self.world_size * workers
        part = self.rank * workers + worker_id
        record_sharded = self.allow_record_sharding and len(self.shard_pairs) < partitions
        selected_pairs = (
            self.shard_pairs
            if record_sharded
            else _partition(self.shard_pairs, self.rank, self.world_size)
        )
        record_idx = 0
        for source, cache in selected_pairs:
            records = _iter_source_shard(source) if cache is None else iter_cached_shard(
                source, cache, structure_field="input_atoms_struct",
                checkpoint_sha256=self.checkpoint_sha256,
            )
            for key, sample, crystal in records:
                if record_sharded:
                    if record_idx % partitions != part:
                        record_idx += 1
                        continue
                    record_idx += 1
                record = sample["record"]
                if self.split_filter is not None and not self.split_filter.keep_train(record):
                    continue
                try:
                    try:
                        target = prepare_alm_edit_target(record.get("atoms_struct"))
                    except ValueError:
                        if self.skip_invalid_targets:
                            continue
                        raise
                    formatted = format_alm_edit_prompt(
                        record, self.tokenizer, crystal=crystal,
                        max_crystal_atoms=self.max_crystal_atoms,
                        max_merged_length=self.max_merged_length,
                    )
                except ValueError as exc:
                    raise ValueError(f"{source} sample {key}: {exc}") from exc
                formatted.setdefault("crystal", torch.empty(0, 256))
                formatted["crystal_target"] = target
                yield formatted


class ALMTextDataset(IterableDataset):
    """Finite, rank/worker-partitioned ALM text instruction dataset."""

    def __init__(
        self,
        shards,
        tokenizer,
        *,
        kind: str,
        max_length: int,
        rank: int,
        world_size: int,
        dedup: bool = True,
        skip_overlength: bool = False,
        allow_record_sharding: bool = False,
    ):
        super().__init__()
        if not isinstance(shards, (list, tuple)) or not shards:
            raise ValueError("shards must be a nonempty ordered list of source tar paths")
        resolved = [Path(s).resolve() for s in shards]
        if len(set(resolved)) != len(resolved):
            raise ValueError("Source shards must be unique")
        _validate_rank(rank, world_size)
        if kind not in ("camel", "arxiv", "mascqa"):
            raise ValueError("kind must be 'camel', 'arxiv', or 'mascqa'")
        if not all(isinstance(value, bool) for value in (dedup, skip_overlength, allow_record_sharding)):
            raise ValueError("dedup, skip_overlength and allow_record_sharding must be bool")
        self.shards = resolved
        self.tokenizer = tokenizer
        self.kind = kind
        self.max_length = max_length
        self.rank = rank
        self.world_size = world_size
        self.dedup = dedup
        self.skip_overlength = skip_overlength
        self.allow_record_sharding = allow_record_sharding

    def __iter__(self):
        deduper = TextDedupFilter(self.kind) if self.dedup else None
        formatter = {
            "camel": format_alm_camel,
            "arxiv": format_alm_arxiv,
            "mascqa": format_alm_mascqa,
        }[self.kind]
        worker = get_worker_info()
        workers = worker.num_workers if worker else 1
        worker_id = worker.id if worker else 0
        partitions = self.world_size * workers
        part = self.rank * workers + worker_id
        record_sharded = self.allow_record_sharding and len(self.shards) < partitions
        shards = self.shards if record_sharded else _partition(self.shards, self.rank, self.world_size)
        record_idx = 0
        for source in shards:
            for key, sample, _ in _iter_source_shard(source):
                record = sample["record"]
                if deduper is not None and not deduper.keep(record):
                    continue
                if record_sharded:
                    assigned = record_idx % partitions == part
                    record_idx += 1
                    if not assigned:
                        continue
                try:
                    formatted = formatter(record, self.tokenizer, max_length=self.max_length)
                except ValueError as exc:
                    if self.skip_overlength and "exceeds max_length" in str(exc):
                        continue
                    raise ValueError(f"{source} sample {key}: {exc}") from exc
                yield formatted
