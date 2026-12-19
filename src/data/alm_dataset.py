"""Finite, explicitly partitioned ALM LLM4Mat training examples."""

from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

from .alm_cached_shard import iter_cached_shard
from .alm_tasks import format_alm_describe, format_alm_property


class CachedALMLLM4MatDataset(IterableDataset):
    """Format verified source/cache pairs without choosing splits or task weights.

    All ranks must use the same ordered shard pairs and the same number of
    DataLoader workers. Each rank/worker receives whole, disjoint shards; the
    caller is responsible for filtering, split hygiene, and equalizing steps.
    """

    def __init__(
        self, shard_pairs, tokenizer, *, task, checkpoint_sha256,
        max_crystal_atoms, max_merged_length, rank, world_size, property_name=None,
    ):
        super().__init__()
        if not isinstance(shard_pairs, (list, tuple)) or not shard_pairs:
            raise ValueError("shard_pairs must be a nonempty ordered list of source/cache pairs")
        pairs = []
        for pair in shard_pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Each shard pair must contain a source tar and cache directory")
            pairs.append((Path(pair[0]).resolve(), Path(pair[1]).resolve()))
        if len({source for source, _ in pairs}) != len(pairs) or len({cache for _, cache in pairs}) != len(pairs):
            raise ValueError("Source shards and caches must each be unique")
        if type(world_size) is not int or world_size < 1 or type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("rank must be an integer in [0, world_size)")
        if task not in ("describe", "property"):
            raise ValueError("task must be 'describe' or 'property'")
        if task == "property" and (not isinstance(property_name, str) or not property_name):
            raise ValueError("property task requires an explicitly selected property_name")
        if task == "describe" and property_name is not None:
            raise ValueError("property_name is only valid for a property task")
        self.shard_pairs = pairs
        self.tokenizer = tokenizer
        self.task = task
        self.checkpoint_sha256 = checkpoint_sha256
        self.max_crystal_atoms = max_crystal_atoms
        self.max_merged_length = max_merged_length
        self.rank = rank
        self.world_size = world_size
        self.property_name = property_name

    def __iter__(self):
        worker = get_worker_info()
        workers = worker.num_workers if worker else 1
        worker_id = worker.id if worker else 0
        partitions = self.world_size * workers
        if len(self.shard_pairs) < partitions:
            raise ValueError(
                f"Need at least {partitions} shard pairs for {self.world_size} ranks "
                f"and {workers} workers per rank"
            )
        partition = self.rank * workers + worker_id
        kwargs = dict(
            max_crystal_atoms=self.max_crystal_atoms,
            max_merged_length=self.max_merged_length,
        )
        for source, cache in self.shard_pairs[partition::partitions]:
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
                    raise ValueError(f"{source} sample {key}: {exc}") from exc
                yield formatted
