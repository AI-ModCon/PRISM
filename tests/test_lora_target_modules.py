import json
import sys
from types import ModuleType

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from src.train import _coerce_listconfig
from src.utils.lora_utils import apply_lora_torchtune, save_lora_adapter


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.v_proj = nn.Linear(4, 4)
        self.lm_head = nn.Linear(4, 4)


@pytest.fixture
def fake_torchtune(monkeypatch):
    peft = ModuleType("torchtune.modules.peft")

    class LoRALinear(nn.Module):
        def __init__(self, in_dim, out_dim, rank, alpha, dropout, use_bias):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
            self.bias = nn.Parameter(torch.empty(out_dim)) if use_bias else None
            self.lora_a = nn.Linear(in_dim, rank, bias=False)
            self.lora_b = nn.Linear(rank, out_dim, bias=False)

    def get_adapter_params(model):
        return {name: p for name, p in model.named_parameters() if "lora_" in name}

    def set_trainable_params(model, adapter_params):
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in adapter_params)

    peft.LoRALinear = LoRALinear
    peft.get_adapter_params = get_adapter_params
    peft.set_trainable_params = set_trainable_params
    for name in ("torchtune", "torchtune.modules"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "torchtune.modules.peft", peft)
    return LoRALinear


def test_target_selection_and_hydra_sidecar(fake_torchtune, tmp_path):
    targets = OmegaConf.create({"targets": ["q_proj"]}).targets
    assert _coerce_listconfig(targets) == ["q_proj"]
    model = TinyBackbone()
    original = model.q_proj.weight.detach().clone()
    apply_lora_torchtune(model, rank=2, target_modules=targets)
    assert isinstance(model.q_proj, fake_torchtune)
    assert isinstance(model.v_proj, nn.Linear)
    torch.testing.assert_close(model.q_proj.weight, original)
    assert {name for name, param in model.named_parameters() if param.requires_grad} == {
        "q_proj.lora_a.weight", "q_proj.lora_b.weight"
    }
    path = tmp_path / "adapter.pt"
    save_lora_adapter(model, str(path), rank=2, target_modules=targets)
    assert json.loads((tmp_path / "adapter.pt.meta.json").read_text())["target_modules"] == ["q_proj"]


@pytest.mark.parametrize("targets", [[], ["q_prj"], ["lm_head"], "q_proj"])
def test_invalid_targets_fail_without_mutating_model(fake_torchtune, targets):
    model = TinyBackbone()
    with pytest.raises((ValueError, TypeError)):
        apply_lora_torchtune(model, target_modules=targets)
    assert isinstance(model.q_proj, nn.Linear)
