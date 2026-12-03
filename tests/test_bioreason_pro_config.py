"""Hydra composition of the BioReason-Pro presets and the config plumbing into ModelConfig/TrainingConfig."""

import os

import pytest
from src.modalities import Modality

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(autouse=True)
def _go_paths(monkeypatch):
    monkeypatch.setenv("GO_OBO_PATH", "/data/go-basic.obo")
    monkeypatch.setenv("GO_EMBEDDINGS_PATH", "/data/go_embeddings.pt")


def _compose(training: str):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.join(REPO, "src", "conf"), version_base=None):
        return compose(
            config_name="config",
            overrides=["model=prism_olmo3_7b_bioreason_pro", f"training={training}", "+data=bioreason_pro"],
        )


@pytest.mark.parametrize("training", ["bioreason_pro_align", "bioreason_pro_sft_full"])
def test_model_config_carries_the_new_modalities(training):
    from src.train import build_model_config

    cfg = _compose(training)
    mc = build_model_config(cfg)
    assert [Modality(m) for m in mc.modalities] == [Modality.TEXT, Modality.DNA, Modality.PROTEIN, Modality.GO_GRAPH]
    assert (mc.d_protein, mc.protein_embedding_layer, mc.max_protein_length, mc.go_num_tokens) == (1536, 37, 1024, 200)
    assert mc.trainable_encoders == ["go_graph"]
    assert mc.mask_padded_modality_tokens is True
    assert mc.modality_start_end_token_indices["protein"] == ("<prot_start>", "<prot_end>")
    assert (mc.go_obo_path, mc.go_embeddings_path) == ("/data/go-basic.obo", "/data/go_embeddings.pt")
    assert mc.d_dna == 2560


def test_stage_flags():
    a, b = _compose("bioreason_pro_align").training, _compose("bioreason_pro_sft_full").training
    assert (a.freeze_llm, a.lora_enabled, a.freeze_vit, list(a.frozen_projectors)) == (True, False, True, ["dna"])
    assert (b.freeze_llm, b.lora_enabled, b.freeze_vit) == (False, False, True)
    assert b.fp32_trainable_weights is False  # DeepSpeed holds the fp32 master weights
    assert a.task == b.task == "bioreason_sft"


def test_data_config_enables_only_the_protein_dataset():
    ov = _compose("bioreason_pro_align").data.dataset_overrides
    assert ov.protein_bioreason_pro.skip is False and ov.dna_bioreason.skip is True


def test_freezing_scenarios_compose():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from src.train import build_model_config

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.join(REPO, "src", "conf"), version_base=None):
        cfg = compose(config_name="config", overrides=[
            "model=prism_olmo3_7b_bioreason_pro", "training=bioreason_pro_sft_full", "+data=bioreason_pro",
            "model.trainable_encoders=[]", "training.freeze_connector=true"])
    assert build_model_config(cfg).trainable_encoders == []
    assert cfg.training.freeze_connector is True and cfg.training.freeze_llm is False
    assert cfg.training.max_steps == 1000
