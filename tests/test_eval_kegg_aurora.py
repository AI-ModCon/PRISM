from types import SimpleNamespace

import torch
from applications.bioreason import eval_kegg_aurora as evaluator
from torch import nn


class Tokenizer:
    eos_token = "<eos>"
    eos_token_id = 99
    pad_token_id = 0

    def __init__(self, fragments):
        self.fragments = fragments

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.fragments[int(token)] for token in ids)

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[3]]))


class Model(nn.Module):
    def __init__(self, tokenizer, generated):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.backbone_tokenizer = tokenizer
        self.generated = torch.tensor([generated])

    def generate(self, *args, **kwargs):
        return self.generated


def test_evaluate_keeps_first_generated_token():
    model = Model(Tokenizer({7: "<answer>", 8: "yes</answer>"}), [7, 8])

    def builder(item, donor):
        return {"text": torch.tensor([[2]])}, "yes"

    result = evaluator.evaluate(model, None, [None], prompt_builder=builder, verbose=False)
    assert result["records"][0]["completion"] == "<answer>yes</answer>"
    assert result["records"][0]["has_answer_tag"]
    assert result["accuracy"] == 1
    assert result["natural_accuracy"] == 1
    assert result["majority_baseline_source"] == "evaluation_labels_reference"


def test_forced_answer_keeps_first_generated_token():
    tokenizer = Tokenizer({7: "yes", 8: "</answer>"})
    model = Model(tokenizer, [7, 8])
    completion = evaluator._force_answer(
        model, tokenizer, torch.device("cpu"), {"text": torch.tensor([[2]])},
        torch.tensor([5, 6]), "reasoning",
    )
    assert evaluator.extract_answer(completion) == "yes"


def test_natural_accuracy_counts_missing_answers_as_incorrect():
    records = [
        {"answer": "yes", "pred": "yes", "correct": True, "has_answer_tag": True,
         "forced": False, "natural_correct": True},
        {"answer": "yes", "pred": "yes", "correct": True, "has_answer_tag": False,
         "forced": True, "natural_correct": False},
    ]
    result = evaluator.summarize(records)
    assert result["accuracy"] == 1
    assert result["natural_accuracy"] == 0.5
    assert result["forced_answer_rate"] == 0.5


def test_training_baseline_and_exact_overlap_are_not_eval_label_baseline():
    def row(ref, var, question, answer):
        return {"reference_sequence": ref, "variant_sequence": var,
                "question": question, "answer": answer}

    train = [row("AAA", "CCC", "q1", "yes"), row("GGG", "TTT", "q2", "yes"),
             row("AAA", "GGG", "q3", "no")]
    heldout = [row("AAA", "CCC", "q1", "no"), row("CCC", "TTT", "q2", "no")]
    result = evaluator.audit_splits(train, heldout)
    assert result["training_majority_label"] == "yes"
    assert result["training_majority_count"] == 2
    assert result["exact_overlap_heldout_rows"] == {
        "reference_variant_pair": 1, "question": 2, "pair_and_question": 1,
    }
    assert len(result["train"]["sha256"]) == 64
