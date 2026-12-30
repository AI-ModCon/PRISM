#!/usr/bin/env python3
"""Score saved SciTS QA predictions using structured shard metadata."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def _clean(text: str) -> str:
    return " ".join(text.strip().rstrip(".!?").split())


def _labels(text: str, choices: list[str], *, multiple: bool) -> list[str] | None:
    """Accept only a complete list of allowed labels, not incidental mentions."""
    choices_by_key = {label.casefold(): label for label in choices}
    if not choices or len(choices_by_key) != len(choices):
        raise ValueError("class_list must contain distinct, nonempty labels")
    alternatives = "|".join(re.escape(label) for label in sorted(choices, key=len, reverse=True))
    separator = r"\s*(?:,|;|\band\b)\s*"
    pattern = rf"(?:{alternatives})(?:{separator}(?:{alternatives}))*"
    text = _clean(text)
    if not re.fullmatch(pattern, text, flags=re.IGNORECASE):
        return None
    labels = [
        choices_by_key[match.group().casefold()]
        for match in re.finditer(rf"(?:{alternatives})", text, flags=re.IGNORECASE)
    ]
    if len(set(labels)) != len(labels) or (not multiple and len(labels) != 1):
        return None
    return labels


def _classification(text: str, dataset_id: str, class_list: dict[str, list[str]]) -> Any:
    if set(class_list) == {"default"}:
        answer = re.sub(
            r"^(?:(?:this (?:time-series data|data(?: of (?:bird|animal) sound)?|audio|signal)|the signal) is "
            r"classified as|classification(?: result)? is|the answer is)\s+",
            "",
            _clean(text),
            flags=re.IGNORECASE,
        )
        labels = _labels(answer, class_list["default"], multiple=dataset_id == "PHU01")
        if labels is None:
            return None
        return labels if dataset_id == "PHU01" else labels[0]

    if dataset_id != "MFU01_MFU02" or set(class_list) != {"diameter", "position"}:
        raise ValueError(f"Unsupported multi-task classification schema for {dataset_id}")
    lines = text.strip().splitlines()
    if len(lines) == 2:
        diameter_text, position_text = lines
    else:
        match = re.fullmatch(
            r"the fault diameter is (.+?),?\s+and (?:the corresponding )?"
            r"(?:location|position) is (.+)",
            _clean(text),
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        diameter_text, position_text = match.groups()
    diameter = _labels(diameter_text, class_list["diameter"], multiple=False)
    position = _labels(position_text, class_list["position"], multiple=False)
    if diameter is None or position is None:
        return None
    return {"diameter": diameter[0], "position": position[0]}


_NEGATIVE = (
    r"no (?:\w+ )*(?:anomal(?:y|ies)|event)(?: was| were| is| are)? detected(?: in this time-series signal)?",
    r"(?:this time series represents )?normal (?:gait patterns|traffic flow conditions|machine operation)",
    r"(?:it was recorded from )?a healthy subject",
    r"it did not rain",
)
_POSITIVE = (
    r"(?:a|an) (?:\w+ )*event was detected(?: in this time-series signal)?",
    r"(?:this time series )?contains (?:industrial machine |traffic flow )?anomalies",
    r"(?:the )?data indicate anomalous conditions",
    r"(?:anomal(?:y|ies))(?: was| were| is| are)? detected",
    r"a freezing anomaly is detected",
    r"it(?:'s| is) raining",
    r"(?:it was recorded from )?a subject with major depressive disorder",
)


def _binary(text: str) -> bool | None:
    text = _clean(text)
    text = re.sub(r"^based on the given information,\s*", "", text, flags=re.IGNORECASE)
    if re.fullmatch(r"yes", text, flags=re.IGNORECASE):
        return True
    if re.fullmatch(r"no", text, flags=re.IGNORECASE):
        return False
    if any(re.fullmatch(pattern, text, flags=re.IGNORECASE) for pattern in _NEGATIVE):
        return False
    if any(re.fullmatch(pattern, text, flags=re.IGNORECASE) for pattern in _POSITIVE):
        return True
    return None


def _event(text: str, dataset_id: str) -> tuple[bool | None, dict[str, int] | None]:
    lines = text.strip().splitlines()
    if len(lines) > 1:
        detected = _binary(lines[0])
        expected = ("start_time",) if dataset_id == "ASU01_ASG02" else ("start_time_p", "start_time_s")
        if detected is True and len(lines) == len(expected) + 1 and all(
            re.fullmatch(r"\d+", line.strip()) for line in lines[1:]
        ):
            return detected, dict(zip(expected, (int(line.strip()) for line in lines[1:]), strict=False))
        return None, None
    parts = re.split(r"(?<=\.)\s+", text.strip(), maxsplit=1)
    detected = _binary(parts[0])
    if len(parts) == 1:
        return detected, None
    if detected is not True:
        return None, None
    if dataset_id == "ASU01_ASG02":
        match = re.fullmatch(r"the starting time index is (\d+)\.?", parts[1], re.IGNORECASE)
        return (detected, {"start_time": int(match[1])}) if match else (None, None)
    match = re.fullmatch(
        r"the starting time index of P-wave is (\d+),\s*S-wave is (\d+)\.?",
        parts[1],
        re.IGNORECASE,
    )
    return (detected, {"start_time_p": int(match[1]), "start_time_s": int(match[2])}) if match else (None, None)


def parse_prediction(
    text: str, dataset_id: str, task_type: str, class_list: dict[str, list[str]] | None = None
) -> tuple[Any, dict[str, int] | None]:
    """Parse without access to gt_class, contain, or answer."""
    if task_type == "classification":
        if not isinstance(class_list, dict) or not all(
            isinstance(key, str)
            and isinstance(value, list)
            and all(isinstance(label, str) and label.strip() for label in value)
            for key, value in class_list.items()
        ):
            raise ValueError("Classification requires a valid class_list")
        return _classification(text, dataset_id, class_list), None
    if task_type == "mcq":
        match = re.fullmatch(
            r"(?:(?:the answer is|option)\s+)?([A-D])(?:\s+is correct)?",
            _clean(text),
            flags=re.IGNORECASE,
        )
        if not match:
            match = re.match(
                r"^\s*([A-D])[.):]\s+(?!(?:(?:or|and)\s+[A-D]\b|[A-D][.):](?:\s|$)))\S",
                text,
                flags=re.IGNORECASE,
            )
        return (match[1].upper() if match else None), None
    if task_type == "anomaly_detection":
        return _binary(text), None
    if task_type == "event_detection":
        if dataset_id not in {"ASU01_ASG02", "EAU01_EAG02"}:
            raise ValueError(f"Unsupported event dataset: {dataset_id}")
        return _event(text, dataset_id)
    raise ValueError(f"Unsupported SciTS QA task: {task_type}")


def _reference(dataset_id: str, task_type: str, gt: dict[str, Any]) -> Any:
    if task_type in {"event_detection", "anomaly_detection"}:
        if not isinstance(gt.get("contain"), bool):
            raise ValueError("gt_result.contain must be a boolean")
        return gt["contain"]
    if task_type == "mcq":
        if not isinstance(gt.get("answer"), str) or gt["answer"] not in {"A", "B", "C", "D"}:
            raise ValueError("gt_result.answer must be an MCQ choice A-D")
        return gt["answer"]
    classes = gt.get("gt_class")
    choices = gt.get("class_list")
    if not isinstance(classes, dict) or not isinstance(choices, dict) or classes.keys() != choices.keys():
        raise ValueError("gt_class and class_list must have identical keys")
    for key, values in classes.items():
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"Invalid ground-truth labels for {key}")
        if any(value not in choices[key] for value in values):
            raise ValueError(f"Ground-truth label not in class_list for {key}")
    if set(classes) == {"default"}:
        values = classes["default"]
        if dataset_id == "PHU01":
            return sorted(values)
        if len(values) != 1:
            raise ValueError(f"Expected one label for {dataset_id}")
        return values[0]
    if any(len(values) != 1 for values in classes.values()):
        raise ValueError("Expected one label per classification task")
    return {key: values[0] for key, values in classes.items()}


def _f1(gold: list[bool], predictions: list[bool], *, epsilon: float = 0.0) -> float:
    tp = sum(g and p for g, p in zip(gold, predictions, strict=False))
    fp = sum(not g and p for g, p in zip(gold, predictions, strict=False))
    fn = sum(g and not p for g, p in zip(gold, predictions, strict=False))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall + epsilon) if precision + recall else 0.0


def _metrics(records: list[dict[str, Any]], task_type: str, dataset_id: str) -> dict[str, Any]:
    valid = [record for record in records if record["parse_status"] == "ok"]
    result: dict[str, Any] = {
        "total": len(records),
        "parsed": len(valid),
        "parse_failures": len(records) - len(valid),
        "coverage": len(valid) / len(records),
        "accuracy_all": sum(record["correct"] is True for record in records) / len(records),
        "accuracy_parsed": None,
    }
    if task_type == "mcq":
        result["uar_parsed"] = None
        result["f1_parsed"] = None
        result["f1_all"] = _mcq_f1(records)
    else:
        result["f1_parsed"] = None
    if task_type == "classification" and dataset_id == "MFU01_MFU02":
        result["f1_parsed_by_task"] = {"diameter": None, "position": None}
    if task_type == "event_detection":
        result["timestamps"] = {"eligible": 0, "parsed": 0, "mean_absolute_error": None}
    if not valid:
        return result
    result["accuracy_parsed"] = sum(record["correct"] is True for record in valid) / len(valid)
    if task_type in {"anomaly_detection", "event_detection"}:
        result["f1_parsed"] = _f1(
            [record["ground_truth"] for record in valid],
            [record["parsed_prediction"] for record in valid],
        )
        if task_type == "event_detection":
            eligible = [r for r in valid if r["ground_truth"] and r["parsed_prediction"]]
            located = [r for r in eligible if r["timestamp_absolute_errors"] is not None]
            errors = [value for r in located for value in r["timestamp_absolute_errors"].values()]
            result["timestamps"] = {
                "eligible": len(eligible),
                "parsed": len(located),
                "mean_absolute_error": sum(errors) / len(errors) if errors else None,
            }
    elif task_type == "classification" and dataset_id == "MFU01_MFU02":
        result["f1_parsed_by_task"] = {
            key: _macro_f1(valid, key=key)
            for key in ("diameter", "position")
        }
        result["f1_parsed"] = sum(result["f1_parsed_by_task"].values()) / 2
    elif task_type == "classification" and dataset_id == "PHU01":
        labels = sorted({label for record in records for label in record["ground_truth"]})
        result["f1_parsed"] = sum(
            _f1(
                [label in record["ground_truth"] for record in valid],
                [label in record["parsed_prediction"] for record in valid],
            )
            for label in labels
        ) / len(labels)
    elif task_type == "classification":
        result["f1_parsed"] = _macro_f1(valid)
    else:
        result["f1_parsed"] = _mcq_f1(valid)
        labels = {record["ground_truth"] for record in valid}
        result["uar_parsed"] = sum(
            sum(record["parsed_prediction"] == label for record in valid if record["ground_truth"] == label)
            / sum(record["ground_truth"] == label for record in valid)
            for label in labels
        ) / len(labels)
    return result


def _mcq_f1(records: list[dict[str, Any]]) -> float:
    gold = [record["ground_truth"] for record in records]
    predicted = [record["parsed_prediction"] for record in records]
    labels = set(gold) | {value for value in predicted if value is not None}
    return sum(
        _f1([value == label for value in gold], [value == label for value in predicted])
        for label in labels
    ) / len(labels)


def _macro_f1(records: list[dict[str, Any]], key: str | None = None) -> float:
    gold = [r["ground_truth"][key] if key else r["ground_truth"] for r in records]
    predictions = [r["parsed_prediction"][key] if key else r["parsed_prediction"] for r in records]
    labels = set(gold)
    return sum(
        _f1([value == label for value in gold], [value == label for value in predictions], epsilon=1e-6)
        for label in labels
    ) / len(labels)


def score_records(inputs: list[dict[str, Any]]) -> dict[str, Any]:
    if not inputs:
        raise ValueError("Input contains no predictions")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    task_types: dict[str, str] = {}
    seen: set[tuple[str, str]] = set()
    for item in inputs:
        metadata = item.get("metadata")
        text = item.get("prediction")
        if not isinstance(metadata, dict) or not isinstance(text, str):
            raise ValueError("Each record requires metadata and a string prediction")
        dataset_id, task_type, sample_id = (metadata.get(key) for key in ("task_id", "task_type", "id"))
        if not all(isinstance(value, str) and value for value in (dataset_id, task_type, sample_id)):
            raise ValueError("Metadata requires string id, task_id, and task_type")
        identity = (dataset_id, sample_id)
        if identity in seen:
            raise ValueError(f"Duplicate sample: {identity}")
        seen.add(identity)
        if dataset_id in task_types and task_types[dataset_id] != task_type:
            raise ValueError(f"Inconsistent task_type for {dataset_id}")
        task_types[dataset_id] = task_type
        gt = metadata.get("gt_result")
        if not isinstance(gt, dict):
            raise ValueError(f"Missing gt_result for {identity}")
        prediction, timestamps = parse_prediction(text, dataset_id, task_type, gt.get("class_list"))
        gold = _reference(dataset_id, task_type, gt)
        if isinstance(prediction, list):
            prediction = sorted(prediction)
        timestamp_errors = None
        if task_type == "event_detection" and gold and prediction is True and timestamps is not None:
            if not all(isinstance(gt.get(key), int) and not isinstance(gt.get(key), bool) for key in timestamps):
                raise ValueError(f"Missing event timestamps for {identity}")
            timestamp_errors = {key: abs(value - gt[key]) for key, value in timestamps.items()}
        groups[dataset_id].append({
            "id": sample_id,
            "task_id": dataset_id,
            "prediction": text,
            "ground_truth": gold,
            "gt_result": gt,
            "parsed_prediction": prediction,
            "parse_status": "ok" if prediction is not None else "unparseable",
            "correct": prediction == gold if prediction is not None else None,
            "parsed_timestamps": timestamps,
            "timestamp_absolute_errors": timestamp_errors,
        })
    return {
        "datasets": {
            dataset_id: {
                "task_type": task_types[dataset_id],
                "metrics": _metrics(records, task_types[dataset_id], dataset_id),
                "records": records,
            }
            for dataset_id, records in sorted(groups.items())
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL records with prediction and metadata")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON with per-record and per-dataset results")
    args = parser.parse_args()
    with args.predictions.open(encoding="utf-8") as reader:
        inputs = [json.loads(line) for line in reader if line.strip()]
    result = score_records(inputs)
    with args.output.open("w", encoding="utf-8") as writer:
        json.dump(result, writer, indent=2, allow_nan=False)
        writer.write("\n")


if __name__ == "__main__":
    main()
