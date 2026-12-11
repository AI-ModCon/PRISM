"""General-ability eval: prompt cleaning, log-likelihood scoring plumbing, retained-ability statistics."""

import importlib.util
import os

import torch

BASE = os.path.join(os.path.dirname(__file__), "..", "applications", "bioreason")


def _load(rel):
    spec = importlib.util.spec_from_file_location(os.path.basename(rel)[:-3], os.path.join(BASE, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ev = _load("eval_general_aurora.py")
rep = _load("helpers/retained_ability_report.py")


class CharTok:
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = [ord(c) % 200 + 1 for c in text]
        out = type("O", (), {})()
        out.input_ids = torch.tensor([ids]) if return_tensors else ids
        return out


class Prefers:
    """LM that puts almost all mass on a fixed next char: 'x' (so continuations of x's score highest)."""

    def __call__(self, input_ids, attention_mask=None):
        vocab = 256
        logits = torch.full((*input_ids.shape, vocab), -10.0)
        logits[..., ord("x") % 200 + 1] = 10.0
        return type("O", (), {"logits": logits})()


def test_hellaswag_preprocess():
    assert ev.hs_preprocess(" A man [header] runs [title] fast.") == "A man runs. fast."
    assert "[" not in ev.hs_preprocess("x [step] y")


def test_loglik_picks_the_continuation_the_model_prefers():
    items = [{"id": "a", "ctx": "q:", "conts": [" abc", " xxx", " abc"], "gold": 1}]
    out = ev.score_loglik(Prefers(), CharTok(), items, torch.device("cpu"), batch_size=2)
    assert out[0]["acc"] == 1 and out[0]["ll"][1] > out[0]["ll"][0]


def test_retained_ability_math_and_verdicts():
    assert abs(rep.retained(0.75, 0.75, 0.25) - 1.0) < 1e-9
    assert abs(rep.retained(0.50, 0.75, 0.25) - 0.5) < 1e-9
    m, b = [1] * 40 + [0] * 60, [1] * 80 + [0] * 20
    by, overall = rep.boot({"t": (m, b, 0.25)}, n_boot=300)
    assert overall[0] < 0.95 and rep.verdict(overall[1], overall[2]) == "FORGOT"
    same = [1] * 50 + [0] * 50
    by, overall = rep.boot({"t": (same, same, 0.25)}, n_boot=300)
    assert abs(overall[0] - 1.0) < 1e-9


def test_calibration_summary():
    items = [{"scores": [5.0, 0.0, 0.0], "gold": 0}, {"scores": [5.0, 0.0, 0.0], "gold": 1}]
    c = rep.calibration(items)
    assert c["confidence"] > 0.98 and 0.45 < c["ece"] < 0.55 and c["margin"] == 0.0  # (5 + -5) / 2


def test_topk_kl_matches_exact_when_k_covers_vocab():
    drift = _load("eval_drift_aurora.py")
    p = torch.tensor([0.5, 0.3, 0.2])
    q = torch.tensor([0.4, 0.4, 0.2])
    exact = float((p * (p.log() - q.log())).sum())
    assert abs(drift.kl_topk(None, p.log(), q.log()) - exact) < 1e-4
    assert drift.kl_topk(None, p.log(), p.log()) < 1e-6
