#!/usr/bin/env python3
"""Enumerate overlength formatted text in staged omnimodal training sources."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile

from tokenizers import Tokenizer

ALM_SYSTEM = "You are an expert at materials science and atomistic structure."
ALM_USER = "<crystal_start><crystal_end>\nDescribe the structure of this material."
EDIT_SYSTEM = (
    "You are an expert materials scientist. When asked to generate a crystal "
    "structure, provide a detailed description and conclude with the structure "
    "generation tokens."
)
CRYSTAL_MARKERS = ("<crystal_start>", "<crystal_end>")
ATOM_TOKENS = tuple(f"[atoms_{i}]" for i in range(8))
CHAT_MARKERS = ("<|im_start|>", "<|im_end|>")
_TOKENIZER = None


def _encoded_length(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def chatml_length(tokenizer, messages):
    total = 0
    for role, content in messages:
        if any(marker in content for marker in CHAT_MARKERS):
            raise ValueError("Message content contains ChatML delimiters")
        if role == "assistant" and not content:
            raise ValueError("Assistant content must not be empty")
        total += sum(
            _encoded_length(tokenizer, part)
            for part in (f"<|im_start|>{role}\n", content, "<|im_end|>", "\n")
        )
    return total


def alm_core_length(tokenizer, record):
    description = record.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("ALM Core requires a nonempty description")
    if any(marker in description for marker in CRYSTAL_MARKERS):
        raise ValueError("ALM Core answer contains crystal markers")
    return chatml_length(tokenizer, (
        ("system", ALM_SYSTEM), ("user", ALM_USER), ("assistant", description)
    ))


def alm_edit_length(tokenizer, record):
    user, anchor = record.get("user_prompt"), record.get("assistant_anchor")
    if not isinstance(user, str) or not user.strip() or not isinstance(anchor, str):
        raise ValueError("ALM Edit requires a nonempty user prompt and a string assistant anchor")
    if any(marker in content for content in (user, anchor) for marker in CRYSTAL_MARKERS + ATOM_TOKENS):
        raise ValueError("ALM Edit prompt or anchor contains reserved tokens")
    has_input = record.get("input_atoms_struct") is not None
    if user.count("<atoms>") != int(has_input) or "<atoms>" in anchor:
        raise ValueError("ALM Edit input structure and <atoms> marker must occur together exactly once")
    if has_input:
        structure = record["input_atoms_struct"]
        if not isinstance(structure, dict) or not isinstance(structure.get("elements"), list) or not structure["elements"]:
            raise ValueError("ALM Edit input structure requires a nonempty elements list")
        user = user.replace("<atoms>", "".join(CRYSTAL_MARKERS))
    return chatml_length(tokenizer, (
        ("system", EDIT_SYSTEM), ("user", user), ("assistant", anchor + "".join(ATOM_TOKENS))
    ))


def tulu_length(tokenizer, record):
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Tulu requires nonempty messages")
    total = 0
    assistant_seen = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError("Tulu message must be a mapping")
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError("Tulu message needs a supported role and string content")
        if any(marker in content for marker in CRYSTAL_MARKERS):
            raise ValueError("Tulu content contains crystal markers")
        total += _encoded_length(tokenizer, f"<|{role}|>\n")
        if role == "assistant":
            if not content.strip():
                raise ValueError("Tulu assistant content must not be empty")
            assistant_seen = True
            total += _encoded_length(tokenizer, content) + 1
            if index + 1 < len(messages):
                total += _encoded_length(tokenizer, "\n")
        else:
            total += _encoded_length(tokenizer, content + "\n")
    if not assistant_seen:
        raise ValueError("Tulu requires an assistant message")
    return total


def kegg_length(tokenizer, item):
    question = str(item.get("question") or "What disease does this DNA sequence exhibit?").strip()
    user = (
        "<|user|>\nReference sequence: <dna_ref_start><dna_ref_end>\n"
        "Variant sequence: <dna_var_start><dna_var_end>\n"
        f"{question}\n"
    )
    answer = re.sub(r"[^\w\s]", "", str(item["answer"]).strip().lower()).strip()
    answer_text = f"Answer: <answer>{answer}</answer>"
    reasoning = str(item.get("reasoning") or "").strip()
    if reasoning:
        assistant = f"<|assistant|>\n<think>\n{reasoning}\n</think>\n\n{answer_text}<|endoftext|>"
    else:
        assistant = f"<|assistant|>\n{answer_text}<|endoftext|>"
    return _encoded_length(tokenizer, user + assistant)


def is_tulu_train(record):
    key = record.get("id")
    if not isinstance(key, str) or not key.strip():
        key = "\0".join(
            f"{m.get('role', '')}:{m.get('content', '')}"
            for m in (record.get("messages") or [])
            if isinstance(m, dict)
        )
    digest = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")
    return digest / float(1 << 64) >= 0.01


def _init_worker(tokenizer_path):
    global _TOKENIZER
    _TOKENIZER = Tokenizer.from_file(tokenizer_path)
    _TOKENIZER.no_truncation()
    _TOKENIZER.no_padding()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches_scits_audit(shard, actual_hash, original_hash, manifest, manifest_hash, qualified_hash):
    if actual_hash == original_hash:
        return True
    if not qualified_hash or manifest_hash != qualified_hash:
        return False
    qualification = manifest.get("history_layout_qualification", {})
    entries = qualification.get("splits", {}).get("shards", {}).get("shards", [])
    matches = [entry for entry in entries if entry.get("name") == shard]
    return (
        len(matches) == 1
        and matches[0].get("source_sha256") == original_hash
        and matches[0].get("output_sha256") == actual_hash
    )


def _scan_shard(task):
    import pyarrow.ipc as ipc
    import pyarrow.parquet as pq

    source, path_str, fragment_str, limit, cache_manifest_str = task
    path = Path(path_str)
    counts = Counter()
    scits_over_budget = []
    exclusions = set()
    expected_source_hash = None
    if cache_manifest_str:
        manifest = json.loads(Path(cache_manifest_str).read_text())
        if not manifest.get("complete"):
            raise ValueError(f"Incomplete cache manifest: {cache_manifest_str}")
        exclusions = {entry["key"] for entry in manifest.get("excluded", [])}
        expected_source_hash = manifest["source_sha256"]

    def records():
        if source == "text_lm":
            idx = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                for record in batch.to_pylist():
                    yield str(idx), record
                    idx += 1
            return
        if source == "kegg_qa":
            with path.open("rb") as stream:
                idx = 0
                for batch in ipc.open_stream(stream):
                    for record in batch.to_pylist():
                        yield str(idx), record
                        idx += 1
            return
        with tarfile.open(path, "r|") as archive:
            for member in archive:
                if source in ("scits_qa", "scits_forecast"):
                    if member.isfile() and member.name.endswith(".text"):
                        yield member.name[:-5], archive.extractfile(member).read().decode("utf-8", errors="replace")
                    continue
                if not member.isfile() or not member.name.endswith(".json"):
                    raise ValueError(f"Unexpected member {member.name} in {path}")
                sample = json.load(archive.extractfile(member))
                yield member.name[:-5], sample["record"]

    with Path(fragment_str).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        for index, (key, record) in enumerate(records()):
            if limit and index >= limit:
                break
            counts["source_records"] += 1
            if key in exclusions:
                counts["cache_excluded"] += 1
                continue
            if source == "text_lm" and not is_tulu_train(record):
                counts["eval_split"] += 1
                continue
            if source == "kegg_qa" and (not record.get("reference_sequence") or not record.get("variant_sequence")):
                counts["missing_sequences"] += 1
                continue
            try:
                if source == "text_lm":
                    length = tulu_length(_TOKENIZER, record)
                elif source == "kegg_qa":
                    length = kegg_length(_TOKENIZER, record)
                elif source in ("scits_qa", "scits_forecast"):
                    length = len(_TOKENIZER.encode(record, add_special_tokens=True).ids)
                elif source == "alm_core":
                    length = alm_core_length(_TOKENIZER, record)
                else:
                    length = alm_edit_length(_TOKENIZER, record)
            except ValueError as exc:
                counts[f"invalid: {exc}"] += 1
                continue
            counts["formatted"] += 1
            if source == "scits_forecast" and length > 3847:
                scits_over_budget.append((path.name, key, length))
            if length > 4096:
                counts["over_4096"] += 1
                if source == "text_lm":
                    record_id = record.get("id")
                elif source.startswith("alm_"):
                    record_id = record.get("row_id")
                else:
                    record_id = ""
                writer.writerow((source, path.name, key, record_id or "", length))
    source_hash = _sha256(path)
    if expected_source_hash is not None and source_hash != expected_source_hash:
        raise ValueError(f"Cache source hash mismatch for {path}")
    return {"source": source, "shard": path.name, "counts": dict(counts),
            "sha256": source_hash, "fragment": fragment_str,
            "scits_over_budget": scits_over_budget}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alm-root", type=Path, required=True)
    parser.add_argument("--alm-cache-root", type=Path, required=True)
    parser.add_argument("--tulu-root", type=Path, required=True)
    parser.add_argument("--scits-root", type=Path, required=True)
    parser.add_argument("--kegg-root", type=Path, required=True)
    parser.add_argument("--dream-root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--scits-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-per-shard", type=int, default=0,
                        help="For validation only; produces an explicitly incomplete audit.")
    parser.add_argument("--limit-shards-per-source", type=int, default=0,
                        help="For validation only; produces an explicitly incomplete audit.")
    args = parser.parse_args()
    if args.workers < 1 or args.limit_per_shard < 0 or args.limit_shards_per_source < 0:
        parser.error("workers must be positive and limits must not be negative")
    summary_path = args.output.with_suffix(".summary.json")
    if args.output.exists() or summary_path.exists():
        raise FileExistsError("Audit output or summary already exists; choose a fresh output path")
    tokenizer_hash = _sha256(args.tokenizer)
    scits = json.loads(args.scits_manifest.read_text())
    if tokenizer_hash != scits["tokenizer_sha256"]:
        raise ValueError("SciTS audit tokenizer fingerprint does not match the scan tokenizer")
    tasks = []
    with tempfile.TemporaryDirectory(prefix="prism-length-audit-", dir=args.output.parent) as tmp:
        tmp = Path(tmp)

        def add(source, path, cache=None):
            tasks.append((source, str(path), str(tmp / f"{len(tasks):06d}.tsv"),
                          args.limit_per_shard, str(cache) if cache else None))

        for path in sorted((args.tulu_root / "data").glob("*.parquet")):
            add("text_lm", path)
        for source, subdir in (("scits_qa", "text"), ("scits_forecast", "numerical")):
            for path in sorted((args.scits_root / subdir / "shards").glob("*.tar")):
                add(source, path)
        kegg_state = json.loads((args.kegg_root / "state.json").read_text())
        for item in kegg_state["_data_files"]:
            add("kegg_qa", args.kegg_root / item["filename"])
        for path in sorted((args.alm_root / "understanding/describe/train").glob("shard-*.tar")):
            cache = args.alm_cache_root / "understanding/describe/train" / path.stem / "manifest.json"
            if cache.is_file():
                add("alm_core", path, cache)
        for bucket in ("describe", "csp", "ood", "app", "atomtxt", "polymorph", "doping"):
            for path in sorted((args.alm_root / "generation" / bucket / "train").glob("shard-*.tar")):
                cache = args.alm_cache_root / "generation" / bucket / "train" / path.stem / "manifest.json"
                if bucket in ("atomtxt", "polymorph", "doping"):
                    if cache.is_file():
                        add(f"alm_edit/{bucket}", path, cache)
                else:
                    add(f"alm_edit/{bucket}", path)
        if args.limit_shards_per_source:
            seen = Counter()
            selected = []
            for task in tasks:
                if seen[task[0]] < args.limit_shards_per_source:
                    selected.append(task)
                    seen[task[0]] += 1
            tasks = selected
        counts_by_source = Counter(task[0] for task in tasks)
        if any(counts_by_source[source] == 0 for source in (
            "text_lm", "scits_qa", "scits_forecast", "kegg_qa", "alm_core", *(f"alm_edit/{b}" for b in
                                     ("describe", "csp", "ood", "app", "atomtxt", "polymorph", "doping"))
        )):
            raise FileNotFoundError(f"One or more sources have no training shards: {counts_by_source}")
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=(str(args.tokenizer),)) as pool:
            futures = {pool.submit(_scan_shard, task): task for task in tasks}
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"{len(results)}/{len(tasks)} {result['source']} {result['shard']}: "
                      f"{result['counts']}", flush=True)
        if _sha256(args.tokenizer) != tokenizer_hash:
            raise RuntimeError("Tokenizer changed during scan")
        complete = args.limit_per_shard == 0 and args.limit_shards_per_source == 0
        if complete:
            actual_scits = sorted(tuple(item) for result in results for item in result["scits_over_budget"])
            expected_scits = sorted((row["shard"], row["key"], row["text_tokens"])
                                    for row in scits["excluded_samples"])
            if actual_scits != expected_scits:
                raise ValueError("SciTS scan differs from the checked-in exclusion manifest")
            numerical_manifest_path = args.scits_root / "numerical" / "manifest.json"
            numerical_manifest = json.loads(numerical_manifest_path.read_text())
            qualification_path = Path(__file__).resolve().parent.parent / "experiments" / "omnimodal_scits_layout_qualification.json"
            qualification = json.loads(qualification_path.read_text())
            numerical_manifest_hash = _sha256(numerical_manifest_path)
            for result in results:
                if result["source"] == "scits_forecast":
                    if not _matches_scits_audit(
                        result["shard"], result["sha256"],
                        scits["forecast_training_shards_sha256"][result["shard"]],
                        numerical_manifest, numerical_manifest_hash,
                        qualification["qualified_numerical_manifest_sha256"],
                    ):
                        raise ValueError(f"SciTS shard changed: {result['shard']}")
        output_tmp = tmp / "output.tsv"
        with output_tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("source", "shard", "key", "record_id", "text_tokens"))
            for result in sorted(results, key=lambda x: (x["source"], x["shard"])):
                with Path(result["fragment"]).open(encoding="utf-8") as fragment:
                    for line in fragment:
                        stream.write(line)
        summary = {
            "format": "prism-omnimodal-text-length-audit-v1",
            "complete": complete,
            "max_text_tokens": 4096,
            "tokenizer_json_sha256": tokenizer_hash,
            "scits_manifest_sha256": _sha256(args.scits_manifest),
            "output_sha256": _sha256(output_tmp),
            "scope": "Training source records; ALM Edit is before target validity and split/dedup filtering.",
            "dream": {"fixed_prompt_tokens": _encoded_length(
                Tokenizer.from_file(str(args.tokenizer)), "Predict yeast promoter expression: "),
                "training_manifest_sha256": _sha256(args.dream_root / "manifest.json")},
            "scits": scits["coverage"],
            "shards": [{k: v for k, v in result.items() if k not in ("fragment", "scits_over_budget")} for result in
                       sorted(results, key=lambda x: (x["source"], x["shard"]))],
        }
        summary_tmp = tmp / "summary.json"
        summary_tmp.write_text(json.dumps(summary, indent=2) + "\n")
        os.link(output_tmp, args.output)
        os.link(summary_tmp, summary_path)


if __name__ == "__main__":
    main()
