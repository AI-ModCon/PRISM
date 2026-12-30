"""Fixed held-out loss loaders for the omnimodal pair experiments."""

import logging
from contextlib import closing
from itertools import islice
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, IterableDataset

from .alm_cached_shard import iter_cached_shard
from .alm_dataset import ALMEditDataset, _finite_property, _iter_source_shard
from .alm_tasks import format_alm_property
from .omnimodal_builder import (
    DEFAULT_ORB_SHA256,
    DreamExpressionDataset,
    KeggQADataset,
    Tulu3ParquetDataset,
    _collate_dream_batch,
    _InterleavedSciTSDataset,
    _require_cached_shards,
)

logger = logging.getLogger(__name__)


class _CoreValidation(IterableDataset):
    def __init__(self, pairs, tokenizer, model_config, orb_sha):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.model_config = model_config
        self.orb_sha = orb_sha

    def __iter__(self):
        for shard, cache in self.pairs:
            with closing(_iter_source_shard(shard)) as source:
                has_mp = any(
                    sample["source"] == "LLM4Mat-Bench/data/mp/validation.csv"
                    for _, sample, _ in source
                )
            if not has_mp:
                continue
            for _, sample, crystal in iter_cached_shard(
                shard, cache, structure_field="cif_structure", checkpoint_sha256=self.orb_sha
            ):
                if sample["source"] != "LLM4Mat-Bench/data/mp/validation.csv":
                    continue
                record = sample["record"]
                if not _finite_property(record.get("formation_energy_per_atom")):
                    continue
                try:
                    yield format_alm_property(
                        record, "formation_energy_per_atom", crystal, self.tokenizer,
                        max_crystal_atoms=self.model_config.max_crystal_atoms,
                        max_merged_length=self.model_config.max_merged_seq_length,
                    )
                except ValueError as exc:
                    if "exceeds max_merged_length" not in str(exc):
                        raise
                    logger.warning("Skipping overlength Core validation record in %s: %s", shard, exc)


class _SciTSValidation(IterableDataset):
    def __init__(self, shards, transform):
        self.shards = shards
        self.transform = transform

    def __iter__(self):
        import webdataset as wds

        from .multi_webdataset import MultiWebDataset

        keys = MultiWebDataset._MODALITY_PIPELINE["time_series"][0]
        for sample in wds.WebDataset(self.shards, nodesplitter=None, shardshuffle=False):
            processed = MultiWebDataset._process_time_series_sample(
                None, tuple(sample.get(key) for key in keys)
            )
            if processed is None:
                raise ValueError(f"Invalid SciTS validation sample {sample.get('__key__')}")
            result = self.transform.transform_sample(processed)
            if result is None:
                raise ValueError(f"SciTS validation transform rejected {sample.get('__key__')}")
            yield result


def build_pair_validation_loaders(cfg, model, tokenizer, collator):
    """Build deterministic, single-example loss loaders for the active pair and text."""
    from transformers import AutoTokenizer

    from .hierarchical_mixture import resolve_hierarchical_preset

    data = cfg.data
    mixture = yaml.safe_load(Path(data.mixture_config).read_text(encoding="utf-8"))
    sources = resolve_hierarchical_preset(mixture, data.mixture_preset)
    model_config = model.config
    max_length = int(model_config.max_merged_seq_length or 2048)
    orb_sha = str(data.get("orb_checkpoint_sha256") or DEFAULT_ORB_SHA256)
    loaders = {}
    if "text_lm" in sources:
        dataset = Tulu3ParquetDataset(
            data.tulu3_root, tokenizer, max_length=max_length, rank=0, world_size=1, split="eval"
        )
        loaders["text_lm"] = DataLoader(dataset, batch_size=1, collate_fn=collator)
    if "alm_core" in sources:
        pairs = _require_cached_shards(
            Path(data.alm_root) / "understanding/describe/validation",
            Path(data.alm_orb_cache) / "understanding/describe/validation",
        )
        loaders["alm_core"] = DataLoader(
            _CoreValidation(pairs, tokenizer, model_config, orb_sha), batch_size=1, collate_fn=collator
        )
    if "alm_edit" in sources:
        pairs = _require_cached_shards(
            Path(data.alm_root) / "generation/atomtxt/eval",
            Path(data.alm_orb_cache) / "generation/atomtxt/eval",
        )
        dataset = ALMEditDataset(
            pairs, tokenizer, checkpoint_sha256=orb_sha,
            max_crystal_atoms=model_config.max_crystal_atoms, max_merged_length=max_length,
            rank=0, world_size=1, skip_invalid_targets=True, skip_overlength_text=True,
        )
        loaders["alm_edit"] = DataLoader(dataset, batch_size=1, collate_fn=collator)
    for source, subdir in (("scits_qa", "text"), ("scits_forecast", "numerical")):
        if source not in sources:
            continue
        from .multi_webdataset import ModalityAwareWebDatasetWrapper

        tokens = int(model.encoders["time_series"].tokens_per_instance())
        text_budget = max_length - tokens
        if text_budget < 1:
            raise ValueError("No SciTS validation text budget remains")
        shards = sorted(str(path) for path in (Path(data.scits_root) / subdir / "val_shards").glob("*.tar"))
        if not shards:
            raise FileNotFoundError(f"No SciTS validation shards for {source}")
        transform = ModalityAwareWebDatasetWrapper.sample_transform(
            tokenizer, "time_series", model_config=model_config, max_length=text_budget + 1
        )
        dataset = _InterleavedSciTSDataset(
            _SciTSValidation(shards, transform),
            tuple(model_config.modality_start_end_token_indices["time_series"]),
            text_budget=text_budget,
        )
        loaders[source] = DataLoader(dataset, batch_size=1, collate_fn=collator)
    if "kegg_qa" in sources or "dream_expr" in sources:
        dna_tokenizer = AutoTokenizer.from_pretrained(
            model_config.dna_model_name, trust_remote_code=True, local_files_only=True
        )
        refs = tuple(model_config.modality_start_end_token_indices["dna_reference"])
        if "kegg_qa" in sources:
            if not data.get("kegg_validation_root"):
                raise ValueError("data.kegg_validation_root is required for KEGG validation")
            dataset = KeggQADataset(
                data.kegg_validation_root, tokenizer, dna_tokenizer, dna_ref_tokens=refs,
                dna_var_tokens=tuple(model_config.modality_start_end_token_indices["dna_variant"]),
                max_length=max_length, max_dna_length=int(getattr(model_config, "max_dna_length", None) or 1024),
                rank=0, world_size=1, split="val",
            )
            loaders["kegg_qa"] = DataLoader(dataset, batch_size=1, collate_fn=collator)
        if "dream_expr" in sources:
            dataset = DreamExpressionDataset(
                data.dream_root, tokenizer, dna_tokenizer, dna_ref_tokens=refs,
                max_dna_length=int(getattr(model_config, "max_dna_length", None) or 64),
                rank=0, world_size=1, split="val",
            )
            loaders["dream_expr"] = DataLoader(dataset, batch_size=1, collate_fn=_collate_dream_batch)
    if set(loaders) != set(sources):
        raise ValueError(f"Missing pair validation loaders: {sorted(set(sources) - set(loaders))}")
    return loaders


def pair_validation_losses(model, loaders, device, max_batches, autocast):
    """Evaluate the same task objectives as training; fail on missing/nonfinite losses."""
    from src.decoders.types import move_tensors

    if max_batches < 1:
        raise ValueError("Validation batch count must be positive")
    metrics = {}
    with torch.no_grad():
        for source, loader in loaders.items():
            values = []
            for batch in islice(loader, max_batches):
                batch = move_tensors(batch, device)
                batch["_task_id"] = source
                batch["_source_id"] = source
                with autocast():
                    if source == "alm_edit":
                        batch.pop("text_labels", None)
                        targets = batch.pop("crystal_target")
                        loss = model(batch, targets={"crystal": targets}, requested_outputs=["crystal"]).losses["crystal"]
                    elif source == "dream_expr":
                        batch.pop("text_labels", None)
                        targets = batch.pop("dna_expression_target")
                        loss = model(
                            batch, targets={"dna_expression": targets}, requested_outputs=["dna_expression"]
                        ).losses["dna_expression"]
                    elif "text_labels" in batch:
                        _, loss = model(batch)
                    else:
                        _, loss = model(batch, labels=batch["text"])
                if loss is None or not torch.isfinite(loss).all():
                    raise ValueError(f"Invalid validation loss for {source}")
                values.append(float(loss.detach().float().item()))
            if not values:
                raise ValueError(f"Validation source {source} produced no batches")
            metrics[source] = {"loss": sum(values) / len(values), "batches": len(values)}
    return metrics
