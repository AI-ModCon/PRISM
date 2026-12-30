import json

import pytest
from applications.timeseries.judge_scits_qa import (
    canonical_judgment,
    encode_judge_input,
    evaluate_judge,
    judge_messages,
    validated_judgment,
)
from applications.timeseries.score_scits_qa import score_records


def _evidence(task_id="MEU04", task_type="mcq", choices=None):
    return {
        "audit_id": "test", "task_id": task_id, "task_type": task_type, "class_list": choices,
        "prompt": "Question: Select a choice.\nAnswer:",
        "prediction": "The answer looks like B.", "hit_generation_limit": False,
    }


@pytest.mark.parametrize(("output", "expected"), [
    ('{"answer":"B","timestamps":null}', ("B", "ok")),
    ('{"answer":null,"timestamps":null}', ("", "abstained")),
    ('{"answer":"B","answer":"A","timestamps":null}', ("", "invalid_judgment")),
    ('{"answer":"E","timestamps":null}', ("", "invalid_judgment")),
    ('{"answer":"B","timestamps":{}}', ("", "invalid_judgment")),
    ('Option B', ("", "invalid_judgment")),
])
def test_judgments_are_strict_and_invalid_outputs_abstain(output, expected):
    canonical, status = canonical_judgment(output, _evidence())
    assert canonical == expected[0]
    assert status.startswith(expected[1])


def test_event_judgment_preserves_only_valid_timestamps():
    evidence = _evidence("EAU01_EAG02", "event_detection")
    answer, status = canonical_judgment(
        '{"answer":true,"timestamps":{"start_time_p":12,"start_time_s":15}}', evidence,
    )
    assert (answer, status) == ("yes\n12\n15", "ok")
    assert canonical_judgment(
        '{"answer":false,"timestamps":{"start_time_p":12,"start_time_s":15}}', evidence,
    )[1].startswith("invalid_judgment")
    assert validated_judgment('{"answer":true,"timestamps":null}', evidence, True) == (
        "", "judge_generation_limit",
    )


def test_plain_judge_prompt_supports_a_base_tokenizer():
    class Encoded(dict):
        def to(self, device):
            self["device"] = device
            return self

    class Tokenizer:
        chat_template = None

        def __call__(self, text, **kwargs):
            assert "Output JSON:" in text and "model_response" in text
            return Encoded(input_ids=[1])

    messages = judge_messages(_evidence())
    encoded = encode_judge_input(Tokenizer(), messages, "plain", "cpu")
    assert encoded["device"] == "cpu"
    with pytest.raises(ValueError, match="chat template"):
        encode_judge_input(Tokenizer(), messages, "chat", "cpu")


def test_judge_receives_no_gold_and_scores_original_output_separately():
    from applications.timeseries.audit_scits_qa import prepare

    raw = {"metadata": {"task_id": "MEU04", "task_type": "mcq", "id": "1",
                        "gt_result": {"answer": "B"}},
           "prediction": "I lean towards the second choice."}
    result = score_records([raw])
    record = result["datasets"]["MEU04"]["records"][0]
    record.update(prompt="Question: Select a choice.\nAnswer:", hit_generation_limit=False)

    def judge(messages):
        public = json.loads(messages[1]["content"])
        assert "gt_result" not in public and "ground_truth" not in public and "answer" not in public
        assert public["model_response"] == raw["prediction"]
        return '{"answer":"B","timestamps":null}', 8, False

    assert "B" not in judge_messages({**_evidence(), "prediction": "unknown"})[1]["content"]
    judged = evaluate_judge(result, judge)
    record = judged["datasets"]["MEU04"]["records"][0]
    assert record["prediction"] == raw["prediction"]
    assert record["judge_canonical_answer"] == "B"
    assert record["correct"] is True
    assert result["datasets"]["MEU04"]["records"][0]["parse_status"] == "unparseable"
    review, manifest = prepare(judged, 1, 0, parser="judge")
    assert manifest["items"][0]["parsed_prediction"] == "B"
    assert "judge_output" not in review["items"][0]
    assert "parsed_prediction" not in review["items"][0]
