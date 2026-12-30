"""Tests for structured SciTS answer parsing and scoring."""

import json
import subprocess
import sys

import pytest
from applications.timeseries.score_scits_qa import parse_prediction, score_records


def _record(task_id, task_type, gt, prediction, sample_id="1"):
    return {
        "metadata": {"id": sample_id, "task_id": task_id, "task_type": task_type, "gt_result": gt},
        "prediction": prediction,
    }


def test_classification_parses_only_complete_unambiguous_answers():
    choices = {"default": ["Walking", "Jogging", "spike and slow wave"]}

    def parse(text):
        return parse_prediction(text, "PHU06", "classification", choices)[0]

    assert parse("This data is classified as walking.") == "Walking"
    assert parse("This data of bird sound is classified as walking.") == "Walking"
    assert parse("spike and slow wave") == "spike and slow wave"
    assert parse("Not walking; jogging.") is None
    assert parse("walking or jogging") is None
    assert parse("walking and jogging") is None
    assert parse("I cannot determine walking") is None


def test_multilabel_and_multitask_are_independent_of_gold():
    classes = {"default": ["NORM", "MI", "CD"]}
    assert parse_prediction("This data is classified as NORM and CD.", "PHU01", "classification", classes)[0] == [
        "NORM", "CD"
    ]
    assert parse_prediction("NORM and NORM", "PHU01", "classification", classes)[0] is None
    classes = {"diameter": ["none", "7 mils", "21 mils"], "position": ["none", "rolling element"]}
    text = "The fault diameter is 21 mils, and the corresponding location is rolling element."
    assert parse_prediction(text, "MFU01_MFU02", "classification", classes)[0] == {
        "diameter": "21 mils", "position": "rolling element"
    }
    assert parse_prediction("none\nnone", "MFU01_MFU02", "classification", classes)[0] == {
        "diameter": "none", "position": "none"
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Based on the given information, no anomalies are detected.", False),
        ("This time series contains industrial machine anomalies.", True),
        ("This time series represents normal machine operation.", False),
        ("Based on the given information, a freezing anomaly is detected.", True),
        ("Based on the given information, it did not rain.", False),
        ("Based on the given information, it's raining.", True),
        ("No anomalies detected, but anomalies are detected.", None),
        ("I cannot determine whether yes or no.", None),
    ],
)
def test_anomaly_negation_and_ambiguity(text, expected):
    assert parse_prediction(text, "MEU01", "anomaly_detection")[0] is expected


def test_mcq_requires_an_explicit_unambiguous_choice():
    assert parse_prediction("Option B is correct.", "MEU04", "mcq")[0] == "B"
    assert parse_prediction("B. Temperatures rose.", "MEU04", "mcq")[0] == "B"
    assert parse_prediction("C: The answer follows.", "MEU04", "mcq")[0] == "C"
    assert parse_prediction("B. or C might be correct", "MEU04", "mcq")[0] is None
    assert parse_prediction("B. C. Both are possible", "MEU04", "mcq")[0] is None
    assert parse_prediction("A or B", "MEU04", "mcq")[0] is None
    assert parse_prediction("not B", "MEU04", "mcq")[0] is None


def test_mcq_macro_f1_includes_parse_failures():
    records = [
        _record("MEU04", "mcq", {"answer": "A"}, "A. Explanation", "1"),
        _record("MEU04", "mcq", {"answer": "B"}, "A. Explanation", "2"),
        _record("MEU04", "mcq", {"answer": "A"}, "unclear", "3"),
    ]
    metrics = score_records(records)["datasets"]["MEU04"]["metrics"]
    assert metrics["coverage"] == pytest.approx(2 / 3)
    assert metrics["f1_all"] == pytest.approx(1 / 4)
    assert metrics["f1_parsed"] == pytest.approx(1 / 3)
    no_parse = score_records([records[2]])["datasets"]["MEU04"]["metrics"]
    assert no_parse["f1_all"] == 0
    assert no_parse["f1_parsed"] is None


def test_event_times_and_conflicting_answers():
    text = "An earthquake event was detected in this time-series signal. The starting time index of P-wave is 500, S-wave is 1916."
    assert parse_prediction(text, "EAU01_EAG02", "event_detection") == (
        True, {"start_time_p": 500, "start_time_s": 1916}
    )
    assert parse_prediction("yes\n12", "ASU01_ASG02", "event_detection") == (True, {"start_time": 12})
    assert parse_prediction("yes\nno", "ASU01_ASG02", "event_detection") == (None, None)
    assert parse_prediction("no. Yes", "ASU01_ASG02", "event_detection") == (None, None)


def test_metrics_preserve_failures_and_score_only_parsed_for_f1():
    gt_a = {"gt_class": {"default": ["A"]}, "class_list": {"default": ["A", "B"]}}
    gt_b = {"gt_class": {"default": ["B"]}, "class_list": {"default": ["A", "B"]}}
    records = [
        _record("ASU03", "classification", gt_a, "A", "1"),
        _record("ASU03", "classification", gt_b, "A", "2"),
        _record("ASU03", "classification", gt_b, "A or B", "3"),
    ]
    result = score_records(records)["datasets"]["ASU03"]
    metrics = result["metrics"]
    assert metrics["total"] == 3
    assert metrics["parsed"] == 2
    assert metrics["coverage"] == pytest.approx(2 / 3)
    assert metrics["accuracy_all"] == pytest.approx(1 / 3)
    assert metrics["accuracy_parsed"] == pytest.approx(1 / 2)
    assert metrics["f1_parsed"] == pytest.approx((2 / 3) / (1 + 1.5e-6) / 2)
    assert result["records"][2]["parse_status"] == "unparseable"
    assert result["records"][2]["prediction"] == "A or B"
    assert result["records"][2]["gt_result"] == gt_b


def test_event_timestamps_are_scored_only_for_detected_positive_events():
    records = [
        _record("ASU01_ASG02", "event_detection", {"contain": True, "start_time": 20}, "yes\n22"),
        _record("ASU01_ASG02", "event_detection", {"contain": True, "start_time": 10}, "yes", "2"),
        _record("ASU01_ASG02", "event_detection", {"contain": False, "start_time": None}, "yes\n8", "3"),
    ]
    metrics = score_records(records)["datasets"]["ASU01_ASG02"]["metrics"]
    assert metrics["timestamps"] == {"eligible": 2, "parsed": 1, "mean_absolute_error": 2.0}


def test_task_metrics_match_independent_sklearn_calculation():
    metrics = pytest.importorskip("sklearn.metrics")
    choices = {"default": ["NORM", "MI", "CD"]}
    gold = [["NORM"], ["MI", "CD"], ["MI"]]
    predicted = ["NORM", "MI", "CD"]
    records = [
        _record("PHU01", "classification", {"gt_class": {"default": labels}, "class_list": choices},
                answer, str(index))
        for index, (labels, answer) in enumerate(zip(gold, predicted, strict=True))
    ]
    actual = score_records(records)["datasets"]["PHU01"]["metrics"]["f1_parsed"]
    expected = sum(
        metrics.f1_score([label in labels for labels in gold], [answer == label for answer in predicted],
                         zero_division=0)
        for label in ("NORM", "MI", "CD")
    ) / 3
    assert actual == pytest.approx(expected)


def test_invalid_metadata_and_duplicates_raise():
    record = _record("MEU01", "anomaly_detection", {"contain": False}, "no")
    with pytest.raises(ValueError, match="Duplicate"):
        score_records([record, record])
    with pytest.raises(ValueError, match="boolean"):
        score_records([_record("MEU01", "anomaly_detection", {"contain": "False"}, "no")])


def test_zero_coverage_metrics_are_explicitly_undefined():
    record = _record("MEU01", "anomaly_detection", {"contain": False}, "possibly")
    metrics = score_records([record])["datasets"]["MEU01"]["metrics"]
    assert metrics["coverage"] == 0
    assert metrics["accuracy_all"] == 0
    assert metrics["accuracy_parsed"] is None
    assert metrics["f1_parsed"] is None


def test_saved_prediction_cli(tmp_path):
    prediction = tmp_path / "predictions.jsonl"
    output = tmp_path / "score.json"
    prediction.write_text(json.dumps(_record("MEU04", "mcq", {"answer": "B"}, "Option B is correct.")) + "\n")
    subprocess.run(
        [sys.executable, "applications/timeseries/score_scits_qa.py", "--predictions", str(prediction),
         "--output", str(output)],
        check=True,
    )
    assert json.loads(output.read_text())["datasets"]["MEU04"]["metrics"]["accuracy_all"] == 1
