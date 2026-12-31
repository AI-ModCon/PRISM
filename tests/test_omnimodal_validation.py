from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from src.data.omnimodal_validation import pair_validation_losses


class _Model:
    def __init__(self):
        self.calls = []

    def __call__(self, batch, **kwargs):
        self.calls.append((batch, kwargs))
        if "requested_outputs" in kwargs:
            output = kwargs["requested_outputs"][0]
            return SimpleNamespace(losses={output: torch.tensor(2.0)})
        return None, torch.tensor(1.0)


def test_pair_validation_uses_each_training_objective_and_batch_limit():
    model = _Model()
    text = {"text": torch.tensor([[1]]), "text_labels": torch.tensor([[1]])}
    edit = {"text": torch.tensor([[1]]), "crystal_target": ["structure"]}
    dream = {"text": torch.tensor([[1]]), "dna_expression_target": torch.tensor([[3.]])}
    result = pair_validation_losses(
        model, {"text_lm": [text, text], "alm_edit": [edit], "dream_expr": [dream]},
        torch.device("cpu"), 1, nullcontext,
    )
    assert result == {
        "text_lm": {"loss": 1.0, "batches": 1},
        "alm_edit": {"loss": 2.0, "batches": 1},
        "dream_expr": {"loss": 2.0, "batches": 1},
    }
    assert model.calls[1][1]["targets"] == {"crystal": ["structure"]}
    torch.testing.assert_close(model.calls[2][1]["targets"]["dna_expression"], torch.tensor([[3.]]))
    assert [batch["_task_id"] for batch, _ in model.calls] == ["text_lm", "alm_edit", "dream_expr"]
    assert "crystal_target" in edit and "dna_expression_target" in dream


def test_pair_validation_rejects_empty_and_nonfinite_losses():
    with pytest.raises(ValueError, match="produced no batches"):
        pair_validation_losses(_Model(), {"text_lm": []}, "cpu", 1, nullcontext)

    def nonfinite(*args, **kwargs):
        return None, torch.tensor(float("nan"))

    with pytest.raises(ValueError, match="Invalid validation loss"):
        pair_validation_losses(nonfinite, {"text_lm": [{"text": torch.tensor([[1]])}]},
                               "cpu", 1, nullcontext)


@pytest.mark.parametrize(("preset", "expected"), [
    ("pair_crystal_no_text", {"text_lm": "tulu-eval", "alm_core": "core", "alm_edit": "edit"}),
    ("single_alm_edit", {"text_lm": "tulu-eval", "alm_edit": "edit"}),
])
def test_validation_includes_tulu_when_absent_from_training(monkeypatch, preset, expected):
    import src.data.omnimodal_validation as validation

    calls = []

    def tulu(*args, **kwargs):
        calls.append(kwargs)
        return "tulu-eval"

    monkeypatch.setattr(validation, "Tulu3ParquetDataset", tulu)
    monkeypatch.setattr(validation, "_require_cached_shards", lambda *args: [])
    monkeypatch.setattr(validation, "_CoreValidation", lambda *args: "core")
    monkeypatch.setattr(validation, "ALMEditDataset", lambda *args, **kwargs: "edit")
    monkeypatch.setattr(validation, "DataLoader", lambda dataset, **kwargs: dataset)
    data = {
        "mixture_config": "src/conf/data/omnimodal_mixture.yaml",
        "mixture_preset": preset,
        "tulu3_root": "/tulu",
        "alm_root": "/alm",
        "alm_orb_cache": "/cache",
    }

    class Config(dict):
        __getattr__ = dict.__getitem__

    model = SimpleNamespace(config=SimpleNamespace(
        max_merged_seq_length=2048, max_crystal_atoms=256,
    ))
    loaders = validation.build_pair_validation_loaders(
        SimpleNamespace(data=Config(data)), model, object(), object()
    )
    assert loaders == expected
    assert calls[0]["split"] == "eval"
