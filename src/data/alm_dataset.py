"""Finite, explicitly partitioned ALM training examples."""

import json
import logging
import math
import random
import tarfile
from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info

from .alm_cached_shard import iter_cached_shard
from .alm_splits import EditSplitFilter, TextDedupFilter
from .alm_tasks import (
    ALMEditSequenceTooLong,
    format_alm_arxiv,
    format_alm_camel,
    format_alm_describe,
    format_alm_edit_prompt,
    format_alm_mascqa,
    format_alm_narrative,
    format_alm_property,
    prepare_alm_edit_target,
)

logger = logging.getLogger(__name__)

_LLM4MAT_PROPERTIES = {
    "cantor_hea": ("Ef_per_atom", "e_above_hull", "volume_per_atom"),
    "gnome": ("Formation_Energy_Per_Atom", "Bandgap", "Decomposition_Energy_Per_Atom", "Density"),
    "hmof": ("max_co2_adsp", "void_fraction", "surface_area_m2g", "lcd", "pld"),
    "jarvis_dft": ("formation_energy_peratom", "optb88vdw_bandgap", "mbj_bandgap", "ehull"),
    "jarvis_qetb": ("energy_per_atom", "indir_gap", "f_enp"),
    "mp": ("formation_energy_per_atom", "band_gap", "energy_above_hull", "density"),
    "omdb": ("bandgap",),
    "oqmd": ("bandgap", "e_form"),
    "qmof": ("bandgap", "lcd", "pld", "energy_total"),
    "snumat": ("Band_gap_HSE", "Band_gap_GGA"),
}
_NARRATIVE_PROPERTIES = {
    "aflow2": ("band gap (eV)", "density (g/cm³)", "energy above hull (eV/atom)",
               "volume (Å³)", "energy per atom (eV/atom)", "formation energy per atom (eV/atom)",
               "enthalpy per atom (eV/atom)"),
    "dft_3d": ("formation energy per atom (eV/atom)", "band gap (eV)", "total energy per atom (eV/atom)",
               "energy above hull (eV/atom)", "density (g/cm³)", "volume (Å³)",
               "total magnetization (μB/f.u.)", "enthalpy per atom (eV/atom)"),
    "mp_3d_2020": ("energy per atom (eV/atom)", "volume (Å³)", "formation energy per atom (eV/atom)",
                   "energy above hull (eV/atom)", "band gap (eV)", "density (g/cm³)",
                   "total magnetization (μB/f.u.)", "enthalpy per atom (eV/atom)"),
    "oqmd": ("_oqmd_band_gap", "_oqmd_delta_e", "_oqmd_stability",
             "Enthalpy per atom (eV/atom)", "density (g/cm3)"),
}


def _finite_property(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (ValueError, OverflowError):
        return False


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


class ALMCoreStructureDataset(IterableDataset):
    """Partition verified CIF and narrative shards for one ALM Core bucket."""

    def __init__(
        self, cif_pairs, narrative_pairs, tokenizer, *, task, checkpoint_sha256,
        max_crystal_atoms, max_merged_length, rank, world_size, seed,
        narrative_eval_keys, skip_overlength=False,
    ):
        super().__init__()
        _validate_rank(rank, world_size)
        if task not in ("describe", "property_apps"):
            raise ValueError("ALM Core structure task must be describe or property_apps")
        if not isinstance(skip_overlength, bool):
            raise ValueError("skip_overlength must be bool")
        cif_pairs = _resolve_pairs(cif_pairs)
        narrative_pairs = _resolve_pairs(narrative_pairs)
        self.pairs = [(source, cache, "cif_structure") for source, cache in cif_pairs]
        self.pairs += [(source, cache, "atoms") for source, cache in narrative_pairs]
        if len({source for source, _, _ in self.pairs}) != len(self.pairs):
            raise ValueError("ALM Core source shards must be unique")
        random.Random(seed).shuffle(self.pairs)
        self.tokenizer = tokenizer
        self.task = task
        self.checkpoint_sha256 = checkpoint_sha256
        self.max_crystal_atoms = max_crystal_atoms
        self.max_merged_length = max_merged_length
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.narrative_eval_keys = narrative_eval_keys
        self.skip_overlength = skip_overlength
        self.epoch = 0

    def __iter__(self):
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        rng = random.Random((worker.seed if worker else self.seed + self.epoch) + self.rank + worker_id)
        self.epoch += 1
        kwargs = dict(max_crystal_atoms=self.max_crystal_atoms, max_merged_length=self.max_merged_length)
        skipped = 0
        for source, cache, field in _partition(self.pairs, self.rank, self.world_size):
            for key, sample, crystal in iter_cached_shard(
                source, cache, structure_field=field, checkpoint_sha256=self.checkpoint_sha256,
            ):
                origin = sample.get("source")
                index = sample.get("source_index")
                if not isinstance(origin, str) or type(index) is not int or index < 0:
                    raise ValueError(f"{source} sample {key}: invalid source provenance")
                record = sample["record"]
                if field == "atoms":
                    if origin not in self.narrative_eval_keys:
                        raise ValueError(f"{source} sample {key}: unknown narrative source {origin!r}")
                    if index in self.narrative_eval_keys[origin]:
                        continue
                    dataset_name = Path(origin).stem.removesuffix("_gpt_narratives")
                    properties = _NARRATIVE_PROPERTIES.get(dataset_name)
                else:
                    dataset_name = Path(origin).parent.name
                    properties = _LLM4MAT_PROPERTIES.get(dataset_name)
                if properties is None:
                    raise ValueError(f"{source} sample {key}: unknown ALM source {origin!r}")

                if self.task == "describe":
                    field_name = "gpt_text" if field == "atoms" else "description"
                    choices = ["describe"] if isinstance(record.get(field_name), str) and record[field_name].strip() else []
                else:
                    choices = [name for name in properties if _finite_property(record.get(name))]
                    if field == "atoms" and isinstance(record.get("gpt_explanation"), str) and record["gpt_explanation"].strip():
                        choices.append("applications")
                if not choices:
                    skipped += 1
                    if skipped <= 5 or skipped % 1000 == 0:
                        logger.warning("Skipping ALM Core %s record without a valid target: %s sample %s (count %d)",
                                       self.task, source, key, skipped)
                    continue
                selected = rng.choice(choices)
                try:
                    if selected == "describe":
                        formatter = format_alm_narrative if field == "atoms" else format_alm_describe
                        extra = {"task": "describe"} if field == "atoms" else {}
                        formatted = formatter(record, crystal, self.tokenizer, **extra, **kwargs)
                    elif selected == "applications":
                        formatted = format_alm_narrative(record, crystal, self.tokenizer, task=selected, **kwargs)
                    else:
                        formatted = format_alm_property(record, selected, crystal, self.tokenizer, **kwargs)
                except ValueError as exc:
                    if self.skip_overlength and "exceeds max_merged_length" in str(exc):
                        skipped += 1
                        if skipped <= 5 or skipped % 1000 == 0:
                            logger.warning("Skipping overlength ALM Core sample %s in %s (count %d)", key, source, skipped)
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
        skip_overlength_text: bool = False,
    ):
        super().__init__()
        pairs = _resolve_pairs(shard_pairs, cache_optional=True)
        _validate_rank(rank, world_size)
        if not isinstance(skip_invalid_targets, bool):
            raise ValueError("skip_invalid_targets must be explicitly True or False")
        if not isinstance(allow_record_sharding, bool):
            raise ValueError("allow_record_sharding must be bool")
        if not isinstance(skip_overlength_text, bool):
            raise ValueError("skip_overlength_text must be bool")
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
        self.skip_overlength_text = skip_overlength_text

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
                except ALMEditSequenceTooLong as exc:
                    if self.skip_overlength_text and exc.text_length > self.max_merged_length:
                        logger.warning("Skipping ALM Edit sample %s in %s: %s", key, source, exc)
                        continue
                    raise ValueError(f"{source} sample {key}: {exc}") from exc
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
                        logger.warning("Skipping overlength ALM %s sample %s in %s", self.kind, key, source)
                        continue
                    raise ValueError(f"{source} sample {key}: {exc}") from exc
                yield formatted
