#!/usr/bin/env python3
"""Audit additional ALM Core training prompts after the base omnimodal scan."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile

from tokenizers import Tokenizer

from src.data.alm_splits import select_narrative_eval_indices
from tools.scan_omnimodal_text_lengths import CRYSTAL_MARKERS, chatml_length

_TOKENIZER = None
_EVAL_INDICES = None


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _init_worker(tokenizer_path, eval_indices):
    global _TOKENIZER, _EVAL_INDICES
    _TOKENIZER = Tokenizer.from_file(tokenizer_path)
    _TOKENIZER.no_truncation()
    _TOKENIZER.no_padding()
    _EVAL_INDICES = eval_indices


def formatted_texts(tokenizer, kind, record):
    if kind == "narrative":
        variants = (
            ("alm_core/describe", "gpt_text",
             "You are an expert at materials science and atomistic structure.",
             "Provide a detailed narrative description of this material and its properties."),
            ("alm_core/property_apps", "gpt_explanation",
             "You are a material scientist reasoning about applications and use cases.",
             "Based on this material's properties, list plausible application areas with reasoning."),
        )
        for source, field, system, question in variants:
            answer = record.get(field)
            if not isinstance(answer, str) or not answer.strip():
                continue
            if any(marker in answer for marker in CRYSTAL_MARKERS):
                raise ValueError(f"Narrative {field} contains crystal markers")
            yield source, chatml_length(tokenizer, (
                ("system", system),
                ("user", "<crystal_start><crystal_end>\n" + question),
                ("assistant", answer),
            ))
        return
    if kind == "arxiv":
        title, categories, answer = record.get("title"), record.get("categories"), record.get("abstract")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("arxiv requires nonempty abstract")
        if (title is not None and not isinstance(title, str)) or (
            categories is not None and not isinstance(categories, str)
        ):
            raise ValueError("arxiv title and categories must be strings or null")
        system = "You are a scientific writing assistant. Given a paper title and arXiv categories, write a plausible abstract."
        question = f"Title: {title or ''}\nCategories: {categories or ''}\n\nAbstract:"
    elif kind == "camel":
        question, answer = record.get("message_1"), record.get("message_2")
        topics = (record.get("topic;"), record.get("topic"), record.get("sub_topic"))
        if any(value is not None and not isinstance(value, str) for value in topics):
            raise ValueError("camel topic fields must be strings")
        system = "You are a helpful science assistant."
        topic, sub_topic = topics[0] or topics[1] or "", topics[2] or ""
        if topic or sub_topic:
            system += f" (Topic: {topic} / {sub_topic})"
    elif kind == "mascqa":
        question, answer = record.get("question"), record.get("answer")
        system = "You are a materials science expert. Answer the question concisely."
    else:
        raise ValueError(f"Unknown ALM Core bucket: {kind}")
    if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"{kind} requires a nonempty question and answer")
    if any(marker in content for content in (system, question, answer) for marker in CRYSTAL_MARKERS):
        raise ValueError(f"{kind} contains crystal markers")
    yield f"alm_core/{kind}", chatml_length(tokenizer, (
        ("system", system), ("user", question), ("assistant", answer),
    ))


def _scan(task):
    kind, path_str, manifest_str, output_str = task
    path = Path(path_str)
    excluded = set()
    expected_hash = None
    if manifest_str:
        manifest = json.loads(Path(manifest_str).read_text())
        if not manifest.get("complete"):
            raise ValueError(f"Incomplete cache: {manifest_str}")
        excluded = {entry["key"] for entry in manifest.get("excluded", [])}
        expected_hash = manifest["source_sha256"]
    counts = Counter()
    with Path(output_str).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        with tarfile.open(path, "r|") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".json"):
                    raise ValueError(f"Unexpected member {member.name} in {path}")
                key = member.name[:-5]
                counts["source_records"] += 1
                if key in excluded:
                    counts["cache_excluded"] += 1
                    continue
                sample = json.load(archive.extractfile(member))
                if kind == "narrative":
                    origin, index = sample["source"], sample["source_index"]
                    if origin not in _EVAL_INDICES:
                        raise ValueError(f"Unknown narrative source {origin}")
                    if index in _EVAL_INDICES[origin]:
                        counts["held_out"] += 1
                        continue
                try:
                    values = list(formatted_texts(_TOKENIZER, kind, sample["record"]))
                except ValueError as exc:
                    counts[f"invalid: {exc}"] += 1
                    continue
                counts["valid_records"] += 1
                for source, length in values:
                    counts[f"{source}:formatted"] += 1
                    if length > 4096:
                        counts[f"{source}:over_4096"] += 1
                        writer.writerow((source, path.parent.name, path.name, key,
                                         sample["source"], sample["source_index"], length))
    digest = _sha256(path)
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"Cache source hash mismatch for {path}")
    return {"kind": kind, "shard": path.name, "counts": dict(counts),
            "sha256": digest, "fragment": output_str}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alm-root", type=Path, required=True)
    parser.add_argument("--alm-cache-root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--limit-shards-per-source", type=int, default=0)
    args = parser.parse_args()
    summary_path = args.output.with_suffix(".summary.json")
    if args.output.exists() or summary_path.exists():
        raise FileExistsError("Output already exists")
    if args.workers < 1 or args.limit_shards_per_source < 0:
        parser.error("Invalid worker count or shard limit")
    understanding = args.alm_root / "understanding"
    manifest_path = understanding / "describe/manifest.json"
    source_manifest = json.loads(manifest_path.read_text())
    eval_indices = select_narrative_eval_indices(source_manifest["splits"]["unspecified"]["sources"])
    tokenizer_hash = _sha256(args.tokenizer)
    with tempfile.TemporaryDirectory(prefix="prism-core-length-audit-", dir=args.output.parent) as tmp:
        temp = Path(tmp)
        tasks = []
        for kind, directory in (
            ("narrative", understanding / "describe/unspecified"),
            ("arxiv", understanding / "arxiv/train"),
            ("camel", understanding / "camel/train"),
            ("mascqa", understanding / "mascqa/train"),
        ):
            paths = sorted(directory.glob("shard-*.tar"))
            if not paths:
                raise FileNotFoundError(f"No shards in {directory}")
            if args.limit_shards_per_source:
                paths = paths[:args.limit_shards_per_source]
            for path in paths:
                cache = args.alm_cache_root / "understanding/describe/unspecified" / path.stem / "manifest.json"
                if kind == "narrative" and not cache.is_file():
                    raise FileNotFoundError(f"Missing cache: {cache}")
                tasks.append((kind, str(path), str(cache) if kind == "narrative" else None,
                              str(temp / f"{len(tasks):06d}.tsv")))
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=(str(args.tokenizer), eval_indices)) as pool:
            futures = [pool.submit(_scan, task) for task in tasks]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"{len(results)}/{len(tasks)} {result['kind']} {result['shard']}: {result['counts']}",
                      flush=True)
        if _sha256(args.tokenizer) != tokenizer_hash:
            raise RuntimeError("Tokenizer changed during scan")
        out_tmp = temp / "output.tsv"
        with out_tmp.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, delimiter="\t", lineterminator="\n").writerow(
                ("source", "split", "shard", "key", "original_source", "source_index", "text_tokens"))
            for result in sorted(results, key=lambda x: (x["kind"], x["shard"])):
                with Path(result["fragment"]).open(encoding="utf-8") as fragment:
                    for line in fragment:
                        stream.write(line)
        summary = {
            "format": "prism-alm-core-text-length-audit-v1",
            "complete": args.limit_shards_per_source == 0,
            "max_text_tokens": 4096,
            "tokenizer_json_sha256": tokenizer_hash,
            "narrative_source_manifest_sha256": _sha256(manifest_path),
            "output_sha256": _sha256(out_tmp),
            "scope": "Narrative training rows exclude held-out indices and cache exclusions. "
                     "Both potentially sampled narrative targets are included. "
                     "Text bucket records are before rank-dependent deduplication.",
            "shards": [{k: v for k, v in result.items() if k != "fragment"} for result in
                       sorted(results, key=lambda x: (x["kind"], x["shard"]))],
        }
        summary_tmp = temp / "summary.json"
        summary_tmp.write_text(json.dumps(summary, indent=2) + "\n")
        os.link(out_tmp, args.output)
        os.link(summary_tmp, summary_path)


if __name__ == "__main__":
    main()
