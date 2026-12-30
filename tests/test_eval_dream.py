import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from applications.omnimodal.eval_dream import evaluate, load_model, scan_split
from src.data.omnimodal_builder import DreamExpressionDataset
from src.decoders.regression import RegressionDecoder


class TextTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [7]


class DnaTokenizer:
    def __call__(self, seq, *, return_tensors, padding, truncation, max_length):
        value = {"AAA": 0, "CCC": 1, "GGG": 2}[seq]
        return {"input_ids": torch.tensor([[value, 0]]), "attention_mask": torch.tensor([[1, 0]])}


class Model:
    def __init__(self):
        self.decoder = RegressionDecoder(1, 1, target_mean=10.0, target_std=2.0)
        with torch.no_grad():
            self.decoder.head[0].weight.fill_(1)
            self.decoder.head[0].bias.zero_()
            self.decoder.head[2].weight.fill_(1)
            self.decoder.head[2].bias.zero_()
        self.batch_sizes = []

    def eval(self):
        self.decoder.eval()

    def predict(self, batch, *, requested_outputs):
        assert requested_outputs == ["dna_expression"]
        assert set(batch) == {"text", "dna"}
        ids, mask = batch["dna"]["dna_reference"]
        assert torch.equal(mask, torch.tensor([[1, 0]] * len(ids)))
        self.batch_sizes.append(len(ids))
        value = self.decoder.generate(ids[:, :1].float())
        return SimpleNamespace(predictions={"dna_expression": value})


def dataset(tmp_path):
    (tmp_path / "val.txt").write_text("AAA\t11\nCCC\t13\nGGG\t15\n")
    return DreamExpressionDataset(
        tmp_path, TextTokenizer(), DnaTokenizer(), dna_ref_tokens=(50, 51),
        max_dna_length=2, rank=0, world_size=1, split="val",
    )


def test_evaluate_all_rows_in_original_units_with_partial_batch(tmp_path):
    model = Model()
    result = evaluate(model, dataset(tmp_path), device=torch.device("cpu"), batch_size=2, baseline=9.0, limit=None)
    assert model.batch_sizes == [2, 1]
    assert [r["prediction"] for r in result["records"]] == [10, 12, 14]
    assert result["count"] == 3 and result["coverage"] == 1
    assert result["metrics"]["mse"] == pytest.approx(1.0)
    assert result["metrics"]["pearson_r"] == pytest.approx(1.0)
    assert result["train_mean_baseline"]["mse"] == pytest.approx((4 + 16 + 36) / 3)
    json.dumps(result, allow_nan=False)


def test_limit_and_undefined_pearson_are_explicit(tmp_path):
    result = evaluate(Model(), dataset(tmp_path), device=torch.device("cpu"), batch_size=2, baseline=9, limit=1)
    assert result["count"] == 1
    assert result["metrics"]["pearson_r"] is None


def test_evaluate_allows_disabling_accelerator_autocast(tmp_path, monkeypatch):
    settings = []
    original_to = torch.Tensor.to

    def fake_autocast(**kwargs):
        settings.append(kwargs)
        return nullcontext()

    def fake_to(tensor, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0].type == "xpu":
            return tensor
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "autocast", fake_autocast)
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    for enabled in (False, True):
        evaluate(Model(), dataset(tmp_path), device=torch.device("xpu"), batch_size=3,
                 baseline=9, limit=None, use_autocast=enabled)
    assert [setting["enabled"] for setting in settings] == [False, True]
    assert all(setting["device_type"] == "xpu" for setting in settings)


def test_scan_split_validates_and_fingerprints_rows(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text("AAA\t10\nCCC\t14\n")
    result = scan_split(path)
    assert result["count"] == 2 and result["target_mean"] == 12
    path.write_text("AAA\t10\nCCC\tnan\n")
    with pytest.raises(ValueError, match="nonfinite"):
        scan_split(path)


def test_invalid_predictions_are_counted_and_baseline_uses_full_split(tmp_path):
    class NonfiniteModel(Model):
        def predict(self, batch, *, requested_outputs):
            result = super().predict(batch, requested_outputs=requested_outputs)
            result.predictions["dna_expression"][0] = float("nan")
            return result

    result = evaluate(NonfiniteModel(), dataset(tmp_path), device=torch.device("cpu"), batch_size=3, baseline=9, limit=None)
    assert result["invalid_predictions"] == 1
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["records"][0]["prediction"] is None
    assert result["train_mean_baseline"]["mse"] == pytest.approx(56 / 3)
    assert result["train_mean_baseline"]["mse_on_valid_predictions"] == 26


def test_unresolved_test_scale_suppresses_mse_and_external_transform_is_applied(tmp_path):
    kwargs = dict(device=torch.device("cpu"), batch_size=3, baseline=9, limit=None)
    unresolved = evaluate(Model(), dataset(tmp_path), score_mse=False, **kwargs)
    assert unresolved["metrics"]["mse"] is None
    assert unresolved["metrics"]["pearson_r"] == pytest.approx(1.0)
    assert unresolved["train_mean_baseline"]["mse"] is None
    transformed = evaluate(Model(), dataset(tmp_path), target_scale=2, target_offset=-12, **kwargs)
    assert [r["raw_target"] for r in transformed["records"]] == [11, 13, 15]
    assert [r["target"] for r in transformed["records"]] == [10, 14, 18]
    assert transformed["metrics"]["mse"] == pytest.approx(20 / 3)
    with pytest.raises(ValueError, match="target_scale"):
        evaluate(Model(), dataset(tmp_path), target_scale=0, **kwargs)


def test_checkpoint_reload_requires_dream_head_and_projector(tmp_path, monkeypatch):
    import src.model
    import src.train
    import src.training.distributed
    from safetensors.torch import load_file, save_file

    class TinyModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.backbone = torch.nn.Linear(1, 1)
            self.encoders = torch.nn.ModuleDict({"dna": torch.nn.Linear(1, 1)})
            self.projectors = torch.nn.ModuleDict({
                "dna": torch.nn.Linear(1, 1), "crystal": torch.nn.Linear(1, 1),
            })
            self.decoders = torch.nn.ModuleDict({"dna_expression": torch.nn.Linear(1, 1)})

    monkeypatch.setattr(src.model, "UnifiedTransformer", TinyModel)
    monkeypatch.setattr(src.train, "build_model_config", lambda cfg: SimpleNamespace())
    monkeypatch.setattr(
        src.training.distributed, "load_model_weights_only",
        lambda model, checkpoint, device: model.load_state_dict(load_file(f"{checkpoint}/model.safetensors")),
    )
    config = tmp_path / "config.yaml"
    config.write_text("training:\n  lora_enabled: false\n")
    trained = TinyModel(None)
    with torch.no_grad():
        trained.decoders["dna_expression"].weight.fill_(3.0)
    weights = tmp_path / "model.safetensors"
    save_file(trained.state_dict(), weights)
    reloaded, _ = load_model(tmp_path, config, torch.device("cpu"))
    assert reloaded.decoders["dna_expression"].weight.item() == 3.0
    reloaded_crystal, _ = load_model(tmp_path, config, torch.device("cpu"), route="crystal")
    torch.testing.assert_close(reloaded_crystal.projectors["crystal"].weight, trained.projectors["crystal"].weight)
    broken = dict(trained.state_dict())
    del broken["decoders.dna_expression.weight"]
    save_file(broken, weights)
    with pytest.raises(ValueError, match="Checkpoint/config mismatch"):
        load_model(tmp_path, config, torch.device("cpu"))
    broken = dict(trained.state_dict())
    broken["backbone.weight"] = torch.zeros(2, 1)
    save_file(broken, weights)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_model(tmp_path, config, torch.device("cpu"))


def test_crystal_edit_loads_lazy_backend_before_restoring_checkpoint(tmp_path, monkeypatch):
    import src.model
    import src.train
    import src.training.distributed
    from safetensors.torch import load_file, save_file

    class Backend(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._diffusion_module = None

        def ensure_loaded(self):
            if self._diffusion_module is None:
                self._diffusion_module = torch.nn.Linear(1, 1)

    class Crystal(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backend = Backend()

    class TinyModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.backbone = torch.nn.Linear(1, 1)
            self.projectors = torch.nn.ModuleDict({"crystal": torch.nn.Linear(1, 1)})
            self.decoders = torch.nn.ModuleDict({"crystal": Crystal()})

    monkeypatch.setattr(src.model, "UnifiedTransformer", TinyModel)
    monkeypatch.setattr(src.train, "build_model_config", lambda cfg: SimpleNamespace())
    monkeypatch.setattr(
        src.training.distributed, "load_model_weights_only",
        lambda model, checkpoint, device: model.load_state_dict(load_file(f"{checkpoint}/model.safetensors")),
    )
    config = tmp_path / "config.yaml"
    config.write_text("training:\n  lora_enabled: false\n")
    trained = TinyModel(None)
    trained.decoders["crystal"].backend.ensure_loaded()
    with torch.no_grad():
        trained.decoders["crystal"].backend._diffusion_module.weight.fill_(7.0)
    weights = tmp_path / "model.safetensors"
    save_file(trained.state_dict(), weights)
    reloaded, _ = load_model(tmp_path, config, torch.device("cpu"), route="crystal_edit")
    assert reloaded.decoders["crystal"].backend._diffusion_module.weight.item() == 7.0
    broken = dict(trained.state_dict())
    del broken["decoders.crystal.backend._diffusion_module.weight"]
    save_file(broken, weights)
    with pytest.raises(ValueError, match="Checkpoint/config mismatch"):
        load_model(tmp_path, config, torch.device("cpu"), route="crystal_edit")
