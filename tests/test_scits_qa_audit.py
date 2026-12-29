import copy
import json
import subprocess
import sys

import pytest
from applications.timeseries.audit_scits_qa import prepare, summarize
from applications.timeseries.score_scits_qa import score_records


def _result():
    rows = []
    for sample_id, prediction in [("1", "A"), ("2", "It looks like B"), ("3", "B")]:
        rows.append({"metadata": {"task_id": "MEU04", "task_type": "mcq",
                                  "id": sample_id, "gt_result": {"answer": "C"}},
                     "prediction": prediction})
    result = score_records(rows)
    for record in result["datasets"]["MEU04"]["records"]:
        record["prompt"] = "Question: Choose.\nAnswer:"
        record["hit_generation_limit"] = False
    result["provenance"] = {"checkpoint_sha256": "example"}
    return result


def test_review_is_blind_deterministic_and_stratified():
    result = _result()
    review, manifest = prepare(result, 1, 21)
    assert (review, manifest) == prepare(result, 1, 21)
    assert [(s["stratum"], s["population"], s["selected"]) for s in manifest["strata"]] == [
        ("parsed", 2, 1), ("unparseable", 1, 1),
    ]
    for item in review["items"]:
        assert not ({"id", "ground_truth", "gt_result", "parsed_prediction", "parse_status"} & item.keys())
        assert item["annotation"] is None
    assert manifest["provenance"] == result["provenance"]


def test_human_agreement_detects_misses_and_rejects_modified_evidence():
    review, manifest = prepare(_result(), 10, 0)
    for item in review["items"]:
        item["annotation"] = {"judgment": "label", "answer": (
            "B" if item["prediction"] == "It looks like B" else item["prediction"])}
    report = summarize(review, manifest)
    assert report["strata"][0]["agreement"] == 2
    assert report["strata"][1]["missed_labels"] == 1
    assert len(report["disagreements"]) == 1
    changed = copy.deepcopy(review)
    changed["items"][0]["prediction"] = "C"
    with pytest.raises(ValueError, match="evidence changed"):
        summarize(changed, manifest)
    review["items"][0]["annotation"] = None
    with pytest.raises(ValueError, match="Missing human annotation"):
        summarize(review, manifest)


def test_human_disagreements_classify_incorrect_parses():
    review, manifest = prepare(_result(), 10, 0)
    for item in review["items"]:
        if item["prediction"] == "A":
            item["annotation"] = {"judgment": "label", "answer": "B"}
        else:
            item["annotation"] = {"judgment": "ambiguous", "answer": None}
    report = summarize(review, manifest)
    parsed, unparsed = report["strata"]
    assert parsed["wrong_labels"] == 1
    assert parsed["parsed_without_label"] == 1
    assert unparsed["agreement"] == 1
    assert unparsed["human_ambiguous"] == 1


def test_event_timestamp_audit_is_separate_from_label_agreement():
    result = score_records([{
        "metadata": {"id": "1", "task_id": "ASU01_ASG02", "task_type": "event_detection",
                     "gt_result": {"contain": True, "start_time": 12}},
        "prediction": "An event was detected. The starting time index is 13.",
    }])
    record = result["datasets"]["ASU01_ASG02"]["records"][0]
    record.update(prompt="Question: Find the event.\nAnswer:", hit_generation_limit=False)
    review, manifest = prepare(result, 1, 0)
    review["items"][0]["annotation"] = {
        "judgment": "label", "answer": True,
        "timestamp_judgment": "values", "timestamps": {"start_time": 14},
    }
    summary = summarize(review, manifest)["strata"][0]
    assert summary["agreement"] == 1
    assert summary["timestamps_audited"] == 1
    assert summary["timestamp_disagreements"] == 1


def test_audit_cli_round_trip(tmp_path):
    results = tmp_path / "results.json"
    review_path = tmp_path / "review.json"
    manifest_path = tmp_path / "manifest.json"
    report_path = tmp_path / "report.json"
    results.write_text(json.dumps(_result()))
    command = [sys.executable, "-m", "applications.timeseries.audit_scits_qa"]
    subprocess.run([*command, "prepare", "--results", str(results), "--review", str(review_path),
                    "--manifest", str(manifest_path), "--per-stratum", "1"], check=True)
    review = json.loads(review_path.read_text())
    for item in review["items"]:
        item["annotation"] = {"judgment": "no_answer", "answer": None}
    review_path.write_text(json.dumps(review))
    subprocess.run([*command, "summarize", "--review", str(review_path), "--manifest",
                    str(manifest_path), "--output", str(report_path)], check=True)
    report = json.loads(report_path.read_text())
    assert sum(row["audited"] for row in report["strata"]) == 2
