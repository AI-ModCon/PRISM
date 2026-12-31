"""Build per-source dataloaders and HomogeneousJointLoader for omnimodal presets."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .alm_dataset import ALMCoreStructureDataset, ALMEditDataset, ALMTextDataset
from .alm_splits import EditSplitFilter, select_narrative_eval_indices, structure_fingerprint
from .hierarchical_mixture import resolve_hierarchical_preset
from .joint_omnimodal import HomogeneousJointLoader
from .tulu3 import assign_tulu3_split, encode_tulu3_sft

DEFAULT_ORB_SHA256 = "5b8dcf334f0bd47a9a84b62f07cee1f819e2293cb665fe423213b23b5f9c3c49"
_EDIT_INPUT_BUCKETS = frozenset({"atomtxt", "polymorph", "doping"})
_EDIT_EVAL_BUCKETS = ("app", "atomtxt", "doping", "ood", "polymorph")
logger = logging.getLogger(__name__)


def _worker_partition(rank: int, world_size: int) -> tuple[int, int]:
    worker = get_worker_info()
    workers = worker.num_workers if worker else 1
    worker_id = worker.id if worker else 0
    return rank * workers + worker_id, world_size * workers


class Tulu3ParquetDataset(IterableDataset):
    """Rank/worker-partitioned Tulu 3 parquet dataset with assistant-only SFT labels."""

    def __init__(
        self,
        root: str | Path,
        tokenizer,
        *,
        max_length: int,
        rank: int,
        world_size: int,
        split: str = "train",
        eval_fraction: float = 0.01,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.parquets = sorted((self.root / "data").glob("*.parquet"))
        if not self.parquets:
            self.parquets = sorted(self.root.glob("*.parquet"))
        if not self.parquets:
            raise FileNotFoundError(f"No Tulu 3 parquet shards found under {self.root}")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.rank = rank
        self.world_size = world_size
        self.split = split
        self.eval_fraction = eval_fraction

    def __iter__(self):
        import pyarrow.parquet as pq

        part, total_parts = _worker_partition(self.rank, self.world_size)
        row_idx = 0
        for path in self.parquets:
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                rows = pf.read_row_group(rg).to_pylist()
                for row in rows:
                    if row_idx % total_parts != part:
                        row_idx += 1
                        continue
                    row_idx += 1
                    if assign_tulu3_split(row, eval_fraction=self.eval_fraction) != self.split:
                        continue
                    try:
                        yield encode_tulu3_sft(row, self.tokenizer, max_length=self.max_length)
                    except ValueError:
                        continue


class DreamExpressionDataset(IterableDataset):
    """Rank/worker-partitioned DREAM yeast promoter expression regression dataset."""

    def __init__(
        self,
        root: str | Path,
        tokenizer,
        dna_tokenizer,
        *,
        dna_ref_tokens: tuple[int, int],
        max_dna_length: int,
        rank: int,
        world_size: int,
        split: str = "train",
    ) -> None:
        super().__init__()
        self.root = Path(root)
        fname = {"train": "train.txt", "val": "val.txt", "test": "filtered_test_data_with_MAUDE_expression.txt"}[split]
        self.path = self.root / fname
        if not self.path.is_file():
            raise FileNotFoundError(f"DREAM split file not found: {self.path}")
        self.tokenizer = tokenizer
        self.dna_tokenizer = dna_tokenizer
        self.dna_ref_tokens = dna_ref_tokens
        self.max_dna_length = max_dna_length
        self.rank = rank
        self.world_size = world_size
        prefix = tokenizer.encode("Predict yeast promoter expression: ", add_special_tokens=False)
        self._prompt_ids = torch.tensor(prefix + [dna_ref_tokens[0], dna_ref_tokens[1]], dtype=torch.long)

    def __iter__(self):
        part, total_parts = _worker_partition(self.rank, self.world_size)
        with self.path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx % total_parts != part:
                    continue
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                seq, value = parts[0], float(parts[1])
                enc = self.dna_tokenizer(
                    seq,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=self.max_dna_length,
                )
                yield {
                    "text": self._prompt_ids.clone(),
                    "dna": {
                        "dna_reference": (
                            enc["input_ids"].squeeze(0),
                            enc["attention_mask"].squeeze(0),
                        )
                    },
                    "dna_expression_target": torch.tensor([value], dtype=torch.float32),
                }


class KeggQADataset(IterableDataset):
    """Rank/worker-partitioned local KEGG DNA QA SFT dataset."""

    def __init__(
        self,
        root: str | Path,
        tokenizer,
        dna_tokenizer,
        *,
        dna_ref_tokens: tuple[int | str, int | str],
        dna_var_tokens: tuple[int | str, int | str],
        max_length: int,
        max_dna_length: int,
        rank: int,
        world_size: int,
        split: str = "train",
        use_reasoning_traces: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"KEGG dataset root not found: {self.root}")
        self.tokenizer = tokenizer
        self.dna_tokenizer = dna_tokenizer
        self.max_length = int(max_length)
        self.max_dna_length = int(max_dna_length)
        self._text_budget = self.max_length - (2 * self.max_dna_length - 4)
        if self._text_budget < 32:
            raise ValueError(
                f"max_length={self.max_length} is too small for two DNA spans of "
                f"max_dna_length={self.max_dna_length} (text budget={self._text_budget})"
            )
        self.rank = rank
        self.world_size = world_size
        self.split = split
        self.use_reasoning_traces = use_reasoning_traces

        def _tag_str(tag: int | str) -> str:
            if isinstance(tag, str):
                return tag
            return tokenizer.convert_ids_to_tokens(int(tag))

        self._ref_tags = (_tag_str(dna_ref_tokens[0]), _tag_str(dna_ref_tokens[1]))
        self._var_tags = (_tag_str(dna_var_tokens[0]), _tag_str(dna_var_tokens[1]))
        self._eos = getattr(tokenizer, "eos_token", None) or "<|endoftext|>"

    def _load_split(self):
        import datasets

        loaded = datasets.load_from_disk(str(self.root))
        if isinstance(loaded, datasets.DatasetDict):
            if self.split not in loaded:
                raise KeyError(
                    f"Split {self.split!r} not found in KEGG dataset at {self.root}; "
                    f"available: {list(loaded.keys())}"
                )
            return loaded[self.split]
        return loaded

    def _render_prompt(self, item):
        question = str(item.get("question") or "What disease does this DNA sequence exhibit?").strip()
        return (
            f"<|user|>\nReference sequence: {self._ref_tags[0]}{self._ref_tags[1]}\n"
            f"Variant sequence: {self._var_tags[0]}{self._var_tags[1]}\n"
            f"{question}\n<|assistant|>\n"
        )

    def build_eval_prompt(self, item, donor=None):
        from .multimodal import clean_kegg_answer

        prompt = self._render_prompt(item)
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        if ids.shape[1] > self._text_budget:
            raise ValueError("KEGG evaluation prompt exceeds the merged sequence budget")
        dna = {}
        for key, field in (("dna_reference", "reference_sequence"), ("dna_variant", "variant_sequence")):
            if not item.get(field):
                raise ValueError(f"KEGG evaluation record is missing {field}")
            dna[key] = dict(self.dna_tokenizer(
                item[field], return_tensors="pt", padding="max_length",
                truncation=True, max_length=self.max_dna_length,
            ))
        return {"text": ids, "dna": dna, "_metadata": [f"{ids.shape[1]} 0"]}, clean_kegg_answer(str(item["answer"]))

    def __iter__(self):
        from .multimodal import clean_kegg_answer

        ds = self._load_split()
        part, total_parts = _worker_partition(self.rank, self.world_size)

        for idx in range(len(ds)):
            if idx % total_parts != part:
                continue
            item = ds[idx]
            ref_seq = item.get("reference_sequence") or ""
            var_seq = item.get("variant_sequence") or ""
            if not ref_seq or not var_seq:
                continue
            answer = clean_kegg_answer(str(item["answer"]))
            reasoning = str(item.get("reasoning") or "").strip() if self.use_reasoning_traces else ""

            prompt_text = self._render_prompt(item)
            prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
            user_body = prompt_text.removesuffix("<|assistant|>\n")
            answer_text = f"Answer: <answer>{answer}</answer>"

            if reasoning:
                answer_overhead = len(
                    self.tokenizer.encode(
                        f"<think>\n\n</think>\n\n{answer_text}{self._eos}",
                        add_special_tokens=False,
                    )
                )
                reasoning_budget = self._text_budget - len(prompt_ids) - answer_overhead - 16
                if reasoning_budget > 0:
                    reasoning_ids = self.tokenizer.encode(reasoning, add_special_tokens=False)
                    if len(reasoning_ids) > reasoning_budget:
                        reasoning = self.tokenizer.decode(
                            reasoning_ids[:reasoning_budget], skip_special_tokens=True
                        )
                else:
                    reasoning = ""

            if reasoning:
                assistant_body = (
                    f"<|assistant|>\n<think>\n{reasoning}\n</think>\n\n{answer_text}{self._eos}"
                )
            else:
                assistant_body = f"<|assistant|>\n{answer_text}{self._eos}"
            full_text = user_body + assistant_body

            full_ids = self.tokenizer(
                full_text,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=self._text_budget,
                add_special_tokens=False,
            ).input_ids.squeeze(0)
            prompt_len = min(len(prompt_ids), int(full_ids.shape[0]))
            text_labels = full_ids.clone()
            text_labels[:prompt_len] = -100
            if not (text_labels != -100).any():
                continue

            ref_enc = self.dna_tokenizer(
                ref_seq,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.max_dna_length,
            )
            var_enc = self.dna_tokenizer(
                var_seq,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.max_dna_length,
            )
            yield {
                "text": full_ids,
                "text_labels": text_labels,
                "dna": {
                    "dna_reference": {
                        "input_ids": ref_enc["input_ids"].squeeze(0),
                        "attention_mask": ref_enc["attention_mask"].squeeze(0),
                    },
                    "dna_variant": {
                        "input_ids": var_enc["input_ids"].squeeze(0),
                        "attention_mask": var_enc["attention_mask"].squeeze(0),
                    },
                },
                "answer": answer,
                "class_weight": torch.tensor(1.0, dtype=torch.float32),
            }


class _InterleavedSciTSDataset(IterableDataset):
    """Adapt prefix-style SciTS WebDataset samples to interleaved-QA text/text_labels."""

    def __init__(self, inner, ts_tokens: tuple[int, int], *, text_budget: int) -> None:
        super().__init__()
        self.inner = inner
        self.ts_tokens = (int(ts_tokens[0]), int(ts_tokens[1]))
        self.text_budget = text_budget

    def __iter__(self):
        start_id, end_id = self.ts_tokens
        prefix = torch.tensor([start_id, end_id], dtype=torch.long)
        for sample in self.inner:
            out = dict(sample)
            text = out["text"]
            if not isinstance(text, torch.Tensor):
                text = torch.tensor(text, dtype=torch.long)
            prompt_len = int(out.pop("_prompt_len", 0))
            metadata = out.pop("_metadata", None)
            if text.numel() > self.text_budget:
                logger.warning(
                    "Skipping SciTS sample %s: text exceeds the %d-token multimodal budget",
                    metadata,
                    self.text_budget,
                )
                continue
            if not (text == start_id).any():
                labels = text.clone()
                if prompt_len > 0:
                    labels[:prompt_len] = -100
                out["text"] = torch.cat([prefix, text], dim=0)
                out["text_labels"] = torch.cat([torch.tensor([-100, -100], dtype=torch.long), labels], dim=0)
            elif "text_labels" not in out:
                labels = text.clone()
                if prompt_len > 0:
                    labels[:prompt_len] = -100
                out["text_labels"] = labels
            if out.get("time_series_target") is None and not (out["text_labels"] != -100).any():
                logger.warning("Skipping SciTS QA example with no supervised answer tokens")
                continue
            yield out


def _pair_cached_shards(source_dir: Path, cache_dir: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for src in sorted(source_dir.glob("shard-*.tar")):
        cache = cache_dir / src.stem
        if (cache / "manifest.json").is_file():
            pairs.append((src, cache))
    if not pairs:
        raise FileNotFoundError(
            f"No completed source/cache pairs found for {source_dir} and {cache_dir}"
        )
    return pairs


def _require_cached_shards(source_dir: Path, cache_dir: Path) -> list[tuple[Path, Path]]:
    shards = sorted(source_dir.glob("shard-*.tar"))
    if not shards:
        raise FileNotFoundError(f"No ALM source shards found under {source_dir}")
    missing = [source.name for source in shards if not (cache_dir / source.stem / "manifest.json").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} completed Orb caches under {cache_dir}; first: {missing[0]}"
        )
    return [(source, cache_dir / source.stem) for source in shards]


def _narrative_eval_keys(understanding_root: Path) -> dict[str, set[int]]:
    import json

    manifest_path = understanding_root / "describe" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "alm-source-records-v1" or manifest.get("complete") is not True:
        raise ValueError(f"Invalid ALM source manifest: {manifest_path}")
    counts = manifest.get("splits", {}).get("unspecified", {}).get("sources")
    return select_narrative_eval_indices(counts)


def _load_edit_eval_filter(eval_dir: Path, *, strict: bool = False) -> EditSplitFilter | None:
    if not eval_dir.is_dir():
        return None
    import json
    import tarfile

    row_ids: set[str] = set()
    fps: set[bytes] = set()
    for shard in sorted(eval_dir.glob("shard-*.tar")):
        with tarfile.open(shard, "r") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                rec = json.load(archive.extractfile(member))["record"]
                rid = rec.get("row_id")
                if rid:
                    row_ids.add(str(rid))
                fp = structure_fingerprint(rec.get("atoms_struct"))
                if fp is not None:
                    fps.add(fp)
                elif strict:
                    raise ValueError(f"Missing target fingerprint in {shard}: {member.name}")
    return EditSplitFilter(eval_row_ids=row_ids, eval_target_fingerprints=fps)


def _load_cross_bucket_edit_holdout(generation_root: Path) -> EditSplitFilter:
    row_ids: set[str] = set()
    fingerprints: set[bytes] = set()
    for bucket in _EDIT_EVAL_BUCKETS:
        eval_dir = generation_root / bucket / "eval"
        if not list(eval_dir.glob("shard-*.tar")):
            raise FileNotFoundError(f"No ALM Edit held-out shards under {eval_dir}")
        bucket_filter = _load_edit_eval_filter(eval_dir, strict=True)
        if bucket_filter is None:
            raise ValueError(f"Unable to load ALM Edit holdout from {eval_dir}")
        row_ids.update(bucket_filter.eval_row_ids)
        fingerprints.update(bucket_filter.eval_target_fingerprints)
    if not fingerprints:
        raise ValueError("ALM Edit cross-bucket holdout contains no target fingerprints")
    return EditSplitFilter(eval_row_ids=row_ids, eval_target_fingerprints=fingerprints)


def _collate_dream_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    texts = torch.stack([s["text"] for s in samples])
    dna_ids = torch.stack([s["dna"]["dna_reference"][0] for s in samples])
    dna_mask = torch.stack([s["dna"]["dna_reference"][1] for s in samples])
    targets = torch.stack([s["dna_expression_target"] for s in samples])
    return {
        "text": texts,
        "dna": {"dna_reference": (dna_ids, dna_mask)},
        "dna_expression_target": targets,
    }


def build_omnimodal_joint_loader(
    cfg: Any,
    model_config: Any,
    train_config: Any,
    tokenizer,
    collator,
    *,
    rank: int,
    world_size: int,
    num_workers: int = 0,
    ts_tokens_per_instance: int | None = None,
) -> HomogeneousJointLoader:
    """Resolve ``cfg.data.mixture_preset`` and build a ``HomogeneousJointLoader``.

    Only sources with positive weight in the resolved preset are instantiated.
    """
    data_cfg = cfg.data
    mixture_path = Path(data_cfg.mixture_config or "src/conf/data/omnimodal_mixture.yaml")
    preset = str(data_cfg.mixture_preset)
    mixture_dict = yaml.safe_load(mixture_path.read_text(encoding="utf-8"))
    weights = resolve_hierarchical_preset(mixture_dict, preset, expand_buckets=True)

    orb_sha = str(data_cfg.get("orb_checkpoint_sha256") or DEFAULT_ORB_SHA256)
    max_atoms = int(getattr(model_config, "max_crystal_atoms", 1792))
    max_len = int(getattr(model_config, "max_merged_seq_length", 2048) or 2048)
    batch_size = int(train_config.batch_size)
    seed = int(getattr(train_config, "seed", 42))
    grad_accum = int(getattr(train_config, "gradient_accumulation_steps", 1))
    sample_every = str(data_cfg.get("sample_every") or "microbatch")

    source_loaders: dict[str, Any] = {}
    dna_tokenizer = None
    narrative_eval_keys = None
    edit_holdout = None
    if data_cfg.get("alm_edit_cross_bucket_holdout", False) and any(
        source.startswith("alm_edit/") for source in weights
    ):
        alm_root = data_cfg.get("alm_root")
        if not alm_root:
            raise ValueError("data.alm_root is required for alm_edit")
        edit_holdout = _load_cross_bucket_edit_holdout(Path(alm_root) / "generation")

    for source_key in weights:
        if source_key == "text_lm":
            root = data_cfg.get("tulu3_root")
            if not root:
                raise ValueError("data.tulu3_root is required when text_lm is enabled")
            ds = Tulu3ParquetDataset(
                root, tokenizer, max_length=max_len, rank=rank, world_size=world_size
            )
            source_loaders[source_key] = DataLoader(
                ds, batch_size=batch_size, collate_fn=collator, num_workers=num_workers
            )
        elif source_key.startswith("alm_core/"):
            alm_root = data_cfg.get("alm_root")
            if not alm_root:
                raise ValueError("data.alm_root is required for alm_core")
            bucket = source_key.split("/", 1)[1]
            understanding = Path(alm_root) / "understanding"
            if bucket in ("describe", "property_apps"):
                cache_root = data_cfg.get("alm_orb_cache")
                if not cache_root:
                    raise ValueError("data.alm_orb_cache is required for ALM Core structure tasks")
                cache = Path(cache_root) / "understanding/describe"
                if narrative_eval_keys is None:
                    narrative_eval_keys = _narrative_eval_keys(understanding)
                ds = ALMCoreStructureDataset(
                    _require_cached_shards(understanding / "describe/train", cache / "train"),
                    _require_cached_shards(understanding / "describe/unspecified", cache / "unspecified"),
                    tokenizer, task=bucket, checkpoint_sha256=orb_sha,
                    max_crystal_atoms=max_atoms, max_merged_length=max_len,
                    rank=rank, world_size=world_size, seed=seed,
                    narrative_eval_keys=narrative_eval_keys,
                    skip_overlength=True,
                )
            elif bucket in ("arxiv", "camel", "mascqa"):
                shards = sorted((understanding / bucket / "train").glob("shard-*.tar"))
                ds = ALMTextDataset(
                    shards, tokenizer, kind=bucket, max_length=max_len, rank=rank,
                    world_size=world_size, skip_overlength=True, allow_record_sharding=True,
                )
            else:
                raise ValueError(f"Unsupported ALM Core bucket {bucket!r}")
            source_loaders[source_key] = DataLoader(
                ds, batch_size=batch_size, collate_fn=collator, num_workers=num_workers
            )
        elif source_key.startswith("alm_edit/"):
            bucket = source_key.split("/", 1)[1]
            alm_root = data_cfg.get("alm_root")
            cache_root = data_cfg.get("alm_orb_cache")
            if not alm_root:
                raise ValueError("data.alm_root is required for alm_edit")
            src_dir = Path(alm_root) / "generation" / bucket / "train"
            if bucket in _EDIT_INPUT_BUCKETS:
                if not cache_root:
                    raise ValueError(f"data.alm_orb_cache is required for alm_edit/{bucket}")
                pairs = _pair_cached_shards(
                    src_dir, Path(cache_root) / "generation" / bucket / "train"
                )
            else:
                shards = sorted(src_dir.glob("shard-*.tar"))
                if not shards:
                    raise FileNotFoundError(f"No ALM Edit shards found under {src_dir}")
                pairs = [(s, None) for s in shards]
            eval_filter = (
                EditSplitFilter(
                    eval_row_ids=edit_holdout.eval_row_ids,
                    eval_target_fingerprints=edit_holdout.eval_target_fingerprints,
                )
                if edit_holdout is not None
                else _load_edit_eval_filter(Path(alm_root) / "generation" / bucket / "eval")
            )
            ds = ALMEditDataset(
                pairs,
                tokenizer,
                checkpoint_sha256=orb_sha,
                max_crystal_atoms=max_atoms,
                max_merged_length=max_len,
                rank=rank,
                world_size=world_size,
                skip_invalid_targets=True,
                split_filter=eval_filter,
                allow_record_sharding=True,
                skip_overlength_text=True,
            )
            source_loaders[source_key] = DataLoader(
                ds, batch_size=batch_size, collate_fn=collator, num_workers=num_workers
            )
        elif source_key == "dream_expr":
            dream_root = data_cfg.get("dream_root")
            if not dream_root:
                raise ValueError("data.dream_root is required when dream_expr is enabled")
            if dna_tokenizer is None:
                from transformers import AutoTokenizer

                dna_model = getattr(
                    model_config,
                    "dna_model_name",
                    "InstaDeepAI/nucleotide-transformer-2.5b-multi-species",
                )
                dna_tokenizer = AutoTokenizer.from_pretrained(dna_model, local_files_only=True)
            ref_tokens = tuple(model_config.modality_start_end_token_indices["dna_reference"])
            ds = DreamExpressionDataset(
                dream_root,
                tokenizer,
                dna_tokenizer,
                dna_ref_tokens=ref_tokens,
                max_dna_length=int(getattr(model_config, "max_dna_length", None) or 64),
                rank=rank,
                world_size=world_size,
            )
            source_loaders[source_key] = DataLoader(
                ds, batch_size=batch_size, collate_fn=_collate_dream_batch, num_workers=num_workers
            )
        elif source_key in ("scits_qa", "scits_forecast"):
            scits_root = data_cfg.get("scits_root")
            if not scits_root:
                raise ValueError(f"data.scits_root is required when {source_key} is enabled")
            from src.data.multi_webdataset import ModalityAwareWebDatasetWrapper

            subdir = "text" if source_key == "scits_qa" else "numerical"
            shard_dir = Path(scits_root) / subdir
            if (shard_dir / "shards").is_dir():
                shard_dir = shard_dir / "shards"
            if not shard_dir.is_dir():
                raise FileNotFoundError(f"SCITS shard directory not found: {shard_dir}")
            text_budget = max_len
            if getattr(model_config, "is_interleaved_qa", False):
                if ts_tokens_per_instance is None or ts_tokens_per_instance < 1:
                    raise ValueError("SciTS interleaving requires the initialized time-series encoder token count")
                text_budget = max_len - ts_tokens_per_instance
                if text_budget < 1:
                    raise ValueError(
                        f"SciTS encoder reserves {ts_tokens_per_instance} tokens, "
                        f"leaving no text budget within {max_len}"
                    )
            ds = ModalityAwareWebDatasetWrapper(
                tokenizer=tokenizer,
                modalities=["time_series"],
                local_shards_dir=str(shard_dir),
                world_size=world_size,
                rank=rank,
                max_length=text_budget + 1 if getattr(model_config, "is_interleaved_qa", False) else text_budget,
                model_config=model_config,
                resampled=True,
            )
            if getattr(model_config, "is_interleaved_qa", False):
                ts_tokens = tuple(model_config.modality_start_end_token_indices["time_series"])
                ds = _InterleavedSciTSDataset(ds, ts_tokens, text_budget=text_budget)
            source_loaders[source_key] = DataLoader(
                ds, batch_size=batch_size, collate_fn=collator, num_workers=num_workers
            )
        elif source_key == "kegg_qa":
            kegg_root = data_cfg.get("kegg_root")
            if not kegg_root or not Path(kegg_root).exists():
                raise FileNotFoundError(f"KEGG dataset root not found: {kegg_root}")
            if dna_tokenizer is None:
                from transformers import AutoTokenizer

                dna_model = getattr(
                    model_config,
                    "dna_model_name",
                    "InstaDeepAI/nucleotide-transformer-2.5b-multi-species",
                )
                dna_tokenizer = AutoTokenizer.from_pretrained(
                    dna_model, trust_remote_code=True, local_files_only=True
                )
            ref_tokens = tuple(
                model_config.modality_start_end_token_indices.get(
                    "dna_reference", ("<dna_ref_start>", "<dna_ref_end>")
                )
            )
            var_tokens = tuple(
                model_config.modality_start_end_token_indices.get(
                    "dna_variant", ("<dna_var_start>", "<dna_var_end>")
                )
            )
            ds = KeggQADataset(
                kegg_root,
                tokenizer,
                dna_tokenizer,
                dna_ref_tokens=ref_tokens,
                dna_var_tokens=var_tokens,
                max_length=max_len,
                max_dna_length=int(getattr(model_config, "max_dna_length", None) or 1024),
                rank=rank,
                world_size=world_size,
            )
            source_loaders[source_key] = DataLoader(
                ds, batch_size=batch_size, collate_fn=collator, num_workers=num_workers
            )
        else:
            raise ValueError(f"Unsupported omnimodal source {source_key!r}")

    return HomogeneousJointLoader(
        source_loaders,
        weights,
        seed=seed,
        grad_accum_steps=grad_accum,
        sample_every=sample_every,
    )
