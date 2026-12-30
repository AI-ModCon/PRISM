#!/usr/bin/env python3
"""Prepare and summarize blind human audits of saved SciTS QA generations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from applications.timeseries.score_scits_qa import parse_prediction  # noqa: E402


def _digest(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def prepare(result: dict[str, Any], per_stratum: int, seed: int, *, parser: str = "deterministic") -> tuple[dict, dict]:
    if per_stratum < 1:
        raise ValueError("per_stratum must be positive")
    if parser not in ("deterministic", "judge"):
        raise ValueError("parser must be deterministic or judge")
    groups: dict[tuple[str, str], list[tuple[dict, dict]]] = defaultdict(list)
    identities: set[tuple[str, str]] = set()
    for dataset_id, dataset in result["datasets"].items():
        task_type = dataset["task_type"]
        for record in dataset["records"]:
            identity = (dataset_id, record["id"])
            if identity in identities:
                raise ValueError(f"Duplicate sample: {identity}")
            identities.add(identity)
            prompt = record.get("prompt")
            if not isinstance(prompt, str) or not prompt.endswith("Answer:"):
                raise ValueError(f"Missing prompt for {identity}; generate with the updated evaluator")
            prediction = record["prediction"]
            if not isinstance(prediction, str) or not isinstance(record.get("hit_generation_limit"), bool):
                raise ValueError(f"Missing generation evidence for {identity}")
            choices = record["gt_result"].get("class_list")
            audit_id = _digest([seed, dataset_id, record["id"]])
            evidence = {
                "audit_id": audit_id, "task_id": dataset_id, "task_type": task_type,
                "prompt": prompt, "class_list": choices, "prediction": prediction,
                "hit_generation_limit": record["hit_generation_limit"],
            }
            parsed_text = prediction
            if parser == "judge":
                from applications.timeseries.judge_scits_qa import validated_judgment

                if not isinstance(record.get("judge_output"), str):
                    raise ValueError(f"Missing judge output for {identity}")
                parsed_text, _ = validated_judgment(
                    record["judge_output"], evidence, record.get("judge_hit_generation_limit"),
                )
                if parsed_text != record.get("judge_canonical_answer"):
                    raise ValueError(f"Judge output and saved canonical answer disagree for {identity}")
            parsed, timestamps = parse_prediction(parsed_text, dataset_id, task_type, choices)
            if isinstance(parsed, list):
                parsed = sorted(parsed)
            status = "parsed" if parsed is not None else "unparseable"
            hidden = {
                "audit_id": audit_id, "id": record["id"], "task_id": dataset_id,
                "stratum": status, "parsed_prediction": parsed, "parsed_timestamps": timestamps,
                "evidence_sha256": _digest(evidence),
            }
            groups[(dataset_id, status)].append((evidence, hidden))
    if not groups:
        raise ValueError("Input contains no predictions")
    review_items, manifest_items, strata = [], [], []
    for (dataset_id, status), rows in sorted(groups.items()):
        selected = sorted(rows, key=lambda row: row[0]["audit_id"])[:per_stratum]
        strata.append({"task_id": dataset_id, "stratum": status, "population": len(rows),
                       "selected": len(selected)})
        for evidence, hidden in selected:
            review_items.append({**evidence, "annotation": None})
            manifest_items.append(hidden)
    # Mixing strata avoids revealing the parser decision through the presentation order.
    review_items.sort(key=lambda item: item["audit_id"])
    manifest_items.sort(key=lambda item: item["audit_id"])
    review = {"instructions": "Annotate model output only; do not use gold labels or parser results.",
              "items": review_items}
    manifest = {"seed": seed, "per_stratum": per_stratum, "parser": parser, "strata": strata,
                "provenance": result.get("provenance"), "selection": result.get("selection"),
                "judge_provenance": result.get("judge_provenance") if parser == "judge" else None,
                "items": manifest_items}
    return review, manifest


def _answer(annotation: dict, evidence: dict) -> Any:
    judgment = annotation.get("judgment")
    answer = annotation.get("answer")
    if judgment in {"ambiguous", "no_answer"}:
        if answer is not None:
            raise ValueError("Ambiguous/no_answer annotations must not specify an answer")
        return None
    if judgment != "label":
        raise ValueError("judgment must be label, ambiguous, or no_answer")
    task, dataset_id, choices = evidence["task_type"], evidence["task_id"], evidence["class_list"]
    valid = False
    if task in {"anomaly_detection", "event_detection"}:
        valid = isinstance(answer, bool)
    elif task == "mcq":
        valid = isinstance(answer, str) and answer in {"A", "B", "C", "D"}
    elif task == "classification" and set(choices) == {"default"}:
        if dataset_id == "PHU01":
            valid = (isinstance(answer, list) and bool(answer)
                     and all(isinstance(value, str) and value in choices["default"] for value in answer)
                     and len(set(answer)) == len(answer))
            if valid:
                answer = sorted(answer)
        else:
            valid = isinstance(answer, str) and answer in choices["default"]
    elif task == "classification":
        valid = (isinstance(answer, dict) and answer.keys() == choices.keys()
                 and all(isinstance(value, str) and value in choices[key] for key, value in answer.items()))
    if not valid:
        raise ValueError(f"Invalid annotated answer for {evidence['audit_id']}")
    return answer


def _timestamps(annotation: dict, evidence: dict) -> tuple[bool, dict | None]:
    status = annotation.get("timestamp_judgment", "not_assessed")
    values = annotation.get("timestamps")
    if status in {"not_assessed", "none", "ambiguous"}:
        if values is not None:
            raise ValueError("Timestamps must be null unless timestamp_judgment is values")
        return status != "not_assessed", None
    expected = ({"start_time"} if evidence["task_id"] == "ASU01_ASG02"
                else {"start_time_p", "start_time_s"})
    if (status != "values" or not isinstance(values, dict) or values.keys() != expected
            or any(not isinstance(value, int) or isinstance(value, bool) or value < 0
                   for value in values.values())):
        raise ValueError(f"Invalid timestamp annotation for {evidence['audit_id']}")
    return True, values


def summarize(review: dict, manifest: dict) -> dict:
    hidden = {item["audit_id"]: item for item in manifest["items"]}
    if len(hidden) != len(manifest["items"]):
        raise ValueError("Duplicate manifest audit ID")
    rows = {}
    for stratum in manifest["strata"]:
        key = (stratum["task_id"], stratum["stratum"])
        if key in rows:
            raise ValueError(f"Duplicate stratum: {key}")
        rows[key] = {**stratum, "audited": 0, "agreement": 0, "missed_labels": 0,
                     "parsed_without_label": 0, "wrong_labels": 0,
                     "human_ambiguous": 0, "human_no_answer": 0, "generation_cap_hits": 0,
                     "timestamps_audited": 0, "timestamp_disagreements": 0}
    disagreements = []
    seen = set()
    for item in review["items"]:
        audit_id = item["audit_id"]
        if audit_id in seen or audit_id not in hidden:
            raise ValueError(f"Unexpected or duplicate audit ID: {audit_id}")
        seen.add(audit_id)
        evidence = {key: value for key, value in item.items() if key != "annotation"}
        saved = hidden[audit_id]
        if _digest(evidence) != saved["evidence_sha256"]:
            raise ValueError(f"Audit evidence changed: {audit_id}")
        annotation = item.get("annotation")
        if not isinstance(annotation, dict):
            raise ValueError(f"Missing human annotation: {audit_id}")
        answer = _answer(annotation, evidence)
        parsed = saved["parsed_prediction"]
        row = rows[(saved["task_id"], saved["stratum"])]
        row["audited"] += 1
        row["generation_cap_hits"] += evidence["hit_generation_limit"]
        if annotation["judgment"] in {"ambiguous", "no_answer"}:
            row[f"human_{annotation['judgment']}"] += 1
        if answer == parsed:
            row["agreement"] += 1
        else:
            category = ("missed_labels" if parsed is None else
                        "parsed_without_label" if answer is None else "wrong_labels")
            row[category] += 1
            disagreements.append({"audit_id": audit_id, "kind": category})
        if evidence["task_type"] == "event_detection":
            assessed, timestamps = _timestamps(annotation, evidence)
            if assessed:
                row["timestamps_audited"] += 1
                if timestamps != saved["parsed_timestamps"]:
                    row["timestamp_disagreements"] += 1
                    disagreements.append({"audit_id": audit_id, "kind": "timestamp"})
    if seen != hidden.keys():
        raise ValueError("Review does not contain every selected audit item")
    if any(row["audited"] != row["selected"] for row in rows.values()):
        raise ValueError("Manifest stratum counts do not match review items")
    return {"strata": list(rows.values()), "disagreements": disagreements}


def _write(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as writer:
        json.dump(value, writer, indent=2, allow_nan=False)
        writer.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    make = subparsers.add_parser("prepare")
    make.add_argument("--results", type=Path, required=True)
    make.add_argument("--review", type=Path, required=True)
    make.add_argument("--manifest", type=Path, required=True)
    make.add_argument("--per-stratum", type=int, default=10)
    make.add_argument("--seed", type=int, default=0)
    make.add_argument("--parser", choices=("deterministic", "judge"), default="deterministic")
    report = subparsers.add_parser("summarize")
    report.add_argument("--review", type=Path, required=True)
    report.add_argument("--manifest", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.review == args.manifest or args.review.exists() or args.manifest.exists():
            raise ValueError("Review and manifest must be distinct, new files")
        result = json.loads(args.results.read_text(encoding="utf-8"))
        review, manifest = prepare(result, args.per_stratum, args.seed, parser=args.parser)
        _write(args.review, review)
        _write(args.manifest, manifest)
    else:
        review = json.loads(args.review.read_text(encoding="utf-8"))
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        _write(args.output, summarize(review, manifest))


if __name__ == "__main__":
    main()
