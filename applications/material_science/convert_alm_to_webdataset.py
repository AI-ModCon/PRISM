#!/usr/bin/env python3
"""Package ALM source records as WebDataset shards, preserving their provenance.

These are staging shards, not model-ready examples. See the accompanying
documentation before using them for training or constructing evaluation splits.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import ijson
import openpyxl
import pyarrow.parquet as pq

GENERATION = {
    "describe": "pretraining/describe.parquet",
    "csp": "pretraining/csp.parquet",
    **{name: f"alm_bench/{name}.parquet" for name in
       ("ood", "app", "atomtxt", "polymorph", "doping")},
}
LLM4MAT = (
    "cantor_hea", "gnome", "hmof", "jarvis_dft", "jarvis_qetb",
    "mp", "omdb", "oqmd", "qmof", "snumat",
)
NARRATIVES = ("dft_3d", "mp_3d_2020", "aflow2", "oqmd")
SPLITS = ("train", "validation", "test")


def json_value(value):
    """Replace non-finite floats with null so samples contain valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_value(item) for item in value]
    return value


class Shards:
    def __init__(self, path: Path, size: int):
        self.path = path
        self.size = size
        self.count = 0
        self.tar = None
        self.shards = []
        self.sources = Counter()
        self.path.mkdir(parents=True, exist_ok=True)

    def write(self, source: str, index: int, record: dict):
        if self.count % self.size == 0:
            if self.tar is not None:
                self.tar.close()
            name = f"shard-{len(self.shards):06d}.tar"
            self.tar = tarfile.open(self.path / name, "w")
            self.shards.append({"name": name, "samples": 0})
        payload = json.dumps(
            {"source": source, "source_index": index, "record": json_value(record)},
            ensure_ascii=False, allow_nan=False, separators=(",", ":"),
        ).encode("utf-8")
        info = tarfile.TarInfo(f"{self.count:012d}.json")
        info.size = len(payload)
        assert self.tar is not None
        self.tar.addfile(info, io.BytesIO(payload))
        self.count += 1
        self.shards[-1]["samples"] += 1
        self.sources[source] += 1

    def close(self):
        if self.tar is not None:
            self.tar.close()


class Bucket:
    def __init__(self, path: Path, shard_size: int):
        self.destination = path
        self.path = path.with_name(path.name + ".incomplete")
        if self.destination.exists() or self.path.exists():
            raise FileExistsError(f"Output or incomplete output already exists: {path}")
        self.shard_size = shard_size
        self.writers = {}
        self.dependencies = []

    def write(self, split: str, source: str, index: int, record: dict):
        if split not in self.writers:
            self.writers[split] = Shards(self.path / split, self.shard_size)
        self.writers[split].write(source, index, record)

    def finish(self):
        for writer in self.writers.values():
            writer.close()
        manifest = {
            "format": "alm-source-records-v1",
            "training_ready": False,
            "complete": True,
            "missing_inputs": [],
            "additional_inputs": self.dependencies,
            "splits": {
                split: {"samples": writer.count, "sources": dict(writer.sources),
                        "shards": writer.shards}
                for split, writer in self.writers.items()
            },
        }
        self.path.mkdir(parents=True, exist_ok=True)
        with (self.path / "manifest.json").open("x", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")
        self.path.rename(self.destination)


def parquet_rows(path: Path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
        yield from batch.to_pylist()


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def convert_generation(root: Path, output: Path, shard_size: int):
    for name, rel in GENERATION.items():
        bucket = Bucket(output / "generation" / name, shard_size)
        paths = [("train", root / "ALM-Bench" / rel)]
        if name in ("ood", "app", "atomtxt", "polymorph", "doping"):
            paths.append(("eval", root / "ALM-Bench" / "alm_bench" / "eval" / f"{name}.parquet"))
        for split, path in paths:
            print(f"Converting {path}", flush=True)
            for index, row in enumerate(parquet_rows(path)):
                bucket.write(split, relative(path, root), index, row)
        bucket.finish()


def convert_structure_sources(root: Path, output: Path, shard_size: int):
    paths = [(dataset, split, root / "LLM4Mat-Bench" / "data" / dataset / f"{split}.csv")
             for dataset in LLM4MAT for split in SPLITS]
    missing = [relative(path, root) for _, _, path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing LLM4Mat inputs:\n" + "\n".join(missing))
    for name in NARRATIVES:
        path = root / "GPT-Narratives-for-Materials" / f"{name}_gpt_narratives.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
    buckets = [Bucket(output / "understanding" / name, shard_size)
               for name in ("describe", "property_apps")]
    csv.field_size_limit(sys.maxsize)
    for _, split, path in paths:
        print(f"Converting {path}", flush=True)
        with path.open(newline="", encoding="utf-8") as f:
            for index, row in enumerate(csv.DictReader(f)):
                for bucket in buckets:
                    bucket.write(split, relative(path, root), index, row)
    for name in NARRATIVES:
        path = root / "GPT-Narratives-for-Materials" / f"{name}_gpt_narratives.parquet"
        print(f"Converting {path}", flush=True)
        for index, row in enumerate(parquet_rows(path)):
            for bucket in buckets:
                bucket.write("unspecified", relative(path, root), index, row)
    for bucket in buckets:
        bucket.finish()


def val_indices(count: int, size: int = 500) -> set[int]:
    indices = list(range(count))
    random.Random(42).shuffle(indices)
    return set(indices[:min(size, count)])


def convert_camel(root: Path, output: Path, shard_size: int):
    with ExitStack() as stack:
        sources = []
        for name in ("chemistry", "physics"):
            directory = root / "camel-ai" / name
            archive = root / "camel-ai" / f"{name}.zip"
            if archive.is_file():
                zipped = stack.enter_context(zipfile.ZipFile(archive))
                members = sorted(info.filename for info in zipped.infolist()
                                 if not info.is_dir() and info.filename.endswith(".json"))
                if len(members) != len(set(members)):
                    raise ValueError(f"Duplicate CAMEL archive members in {archive}")
                sources.extend((f"{relative(archive, root)}!{member}", zipped, member)
                               for member in members)
            elif directory.is_dir():
                members = sorted(directory.glob("*.json"))
                sources.extend((relative(path, root), None, path) for path in members)
            else:
                raise FileNotFoundError(f"Neither {archive} nor {directory} exists")
            if not members:
                raise ValueError(f"No CAMEL JSON files in {archive} or {directory}")
        validation = val_indices(len(sources))
        bucket = Bucket(output / "understanding" / "camel", shard_size)
        for index, (source, zipped, member) in enumerate(sources):
            if zipped is None:
                with member.open(encoding="utf-8") as f:
                    row = json.load(f)
            else:
                with zipped.open(member) as f:
                    row = json.load(f)
            bucket.write("validation" if index in validation else "train",
                         source, 0, row)
        bucket.finish()


def arxiv_rows(path: Path):
    with path.open("rb") as f:
        yield from ijson.items(f, "item", use_float=True)


def convert_arxiv(root: Path, output: Path, shard_size: int):
    path = root / "jarvis" / "arXivdataset.json"
    print(f"Counting {path}", flush=True)
    count = sum(1 for _ in arxiv_rows(path))
    validation = val_indices(count)
    bucket = Bucket(output / "understanding" / "arxiv", shard_size)
    for index, row in enumerate(arxiv_rows(path)):
        bucket.write("validation" if index in validation else "train",
                     relative(path, root), index,
                     {key: row.get(key) for key in ("id", "title", "categories", "abstract")})
    bucket.finish()


def convert_mascqa(root: Path, output: Path, shard_size: int):
    questions_path = root / "MaScQA" / "mascqa-eval.json"
    scores_path = root / "MaScQA" / "scoresheets" / "all_questions.xlsx"
    with questions_path.open(encoding="utf-8") as f:
        grouped = json.load(f)
    questions = {qid: question for topic in grouped.values()
                 for qid, question in zip(topic["qids"], topic["questions"])}
    book = openpyxl.load_workbook(scores_path, read_only=True, data_only=True)
    try:
        rows = book.active.iter_rows(values_only=True)
        header = next(rows)
        indices = {name: header.index(name) for name in
                   ("Question Info", "Correct Answer", "Question Type", "TOPIC")}
        records = []
        for row in rows:
            qid = row[indices["Question Info"]]
            if qid in questions:
                records.append({"id": qid, "question": questions[qid],
                                "answer": str(row[indices["Correct Answer"]]).strip(),
                                "question_type": row[indices["Question Type"]],
                                "topic": row[indices["TOPIC"]]})
    finally:
        book.close()
    by_topic = defaultdict(list)
    for index, row in enumerate(records):
        by_topic[row["topic"]].append(index)
    rng = random.Random(42)
    validation = set()
    for topic in sorted(by_topic):
        indices = by_topic[topic][:]
        rng.shuffle(indices)
        validation.update(indices[:max(1, round(0.2 * len(indices)))])
    bucket = Bucket(output / "understanding" / "mascqa", shard_size)
    bucket.dependencies.append(relative(scores_path, root))
    for index, row in enumerate(records):
        bucket.write("validation" if index in validation else "train",
                     relative(questions_path, root), index, row)
    bucket.finish()


def validate_inputs(root: Path, family: str):
    if family == "generation":
        paths = [root / "ALM-Bench" / rel for rel in GENERATION.values()]
        paths.extend(root / "ALM-Bench" / "alm_bench" / "eval" / f"{name}.parquet"
                     for name in GENERATION if name in ("ood", "app", "atomtxt", "polymorph", "doping"))
    else:
        paths = [root / "LLM4Mat-Bench" / "data" / dataset / f"{split}.csv"
                 for dataset in LLM4MAT for split in SPLITS]
        paths.extend(root / "GPT-Narratives-for-Materials" / f"{name}_gpt_narratives.parquet"
                     for name in NARRATIVES)
        paths.extend((root / "jarvis" / "arXivdataset.json",
                      root / "MaScQA" / "mascqa-eval.json",
                      root / "MaScQA" / "scoresheets" / "all_questions.xlsx"))
    missing = [relative(path, root) for path in paths if not path.is_file()]
    if family == "understanding":
        for name in ("chemistry", "physics"):
            archive = root / "camel-ai" / f"{name}.zip"
            directory = root / "camel-ai" / name
            if not archive.is_file() and not any(directory.glob("*.json")):
                missing.append(f"camel-ai/{name}.zip or camel-ai/{name}/*.json")
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=("generation", "understanding"), required=True)
    parser.add_argument("--samples-per-shard", type=int, default=10000)
    args = parser.parse_args()
    if args.samples_per_shard <= 0:
        parser.error("--samples-per-shard must be positive")
    validate_inputs(args.data_root, args.family)
    if args.family == "generation":
        convert_generation(args.data_root, args.output, args.samples_per_shard)
    else:
        convert_structure_sources(args.data_root, args.output, args.samples_per_shard)
        convert_camel(args.data_root, args.output, args.samples_per_shard)
        convert_arxiv(args.data_root, args.output, args.samples_per_shard)
        convert_mascqa(args.data_root, args.output, args.samples_per_shard)


if __name__ == "__main__":
    main()
