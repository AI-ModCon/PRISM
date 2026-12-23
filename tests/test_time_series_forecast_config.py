"""Decoder-only composition and offline Qwen3 forecasting API checks.

The real Transformers Qwen3 fixture retains Qwen3-0.6B's 1024-wide hidden
states but uses one random layer and a tiny vocabulary. It does not load the
pretrained Qwen checkpoint or execute the separate Intern-S2 input encoder.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from src.config import ModelConfig

pytestmark = pytest.mark.unit

CONF = Path(__file__).resolve().parents[1] / "src" / "conf"


@pytest.mark.parametrize("study_id, backbone, width, batch_size, accumulation", [
    ("PRISM-QWEN3-0-6B-SCITS-TASK-MIXTURE", "Qwen/Qwen3-0.6B", 1024, 2, 16),
    ("PRISM-OLMO-1B-SCITS-TASK-MIXTURE", "allenai/OLMo-1B-0724-hf", 2048, 2, 16),
])
def test_scits_task_mixture_sweep_composes_all_adaptation_regimes(
    monkeypatch, study_id, backbone, width, batch_size, accumulation
):
    from tools._launch_common import lookup_experiment

    monkeypatch.setenv("HF_HOME", "/tmp/scits-test-hf")
    catalog = CONF.parents[1] / "experiments" / "LLM_timeseries_scaling.yaml"
    catalog_data = OmegaConf.load(catalog)
    study = next(item for item in catalog_data.experiments if item.id == study_id)
    assert len(study.variants) == 15
    for regime in ("PROJECTOR", "ENCODER", "BACKBONE"):
        for text_percent in (0, 25, 50, 75, 100):
            variant_id = f"{study_id}-{regime}-TEXT{text_percent}"
            _, parent, overrides = lookup_experiment(catalog, variant_id)
            assert parent["id"] == study_id
            hydra_overrides = [
                f"{key}={value}"
                for key, value in overrides.items()
            ]
            with initialize_config_dir(version_base=None, config_dir=str(CONF)):
                cfg = compose(config_name="config", overrides=hydra_overrides)
            assert cfg.exp.scits_text_fraction == text_percent / 100
            assert cfg.exp.scits_numerical_fraction == 1 - text_percent / 100
            assert cfg.model.output_decoders == ["text", "time_series"]
            assert cfg.model.backbone_id == backbone
            assert cfg.model.d_text == width
            assert cfg.model.mask_padded_modality_tokens is True
            assert cfg.training.batch_size == batch_size
            assert cfg.training.gradient_accumulation_steps == accumulation
            assert batch_size * accumulation == 32
            assert cfg.model.decoder_loss_weights.time_series == 1.0
            assert cfg.training.freeze_llm is (regime != "BACKBONE")
            assert cfg.model.freeze_backbone is (regime != "BACKBONE")
            assert cfg.model.freeze_encoders is (regime == "PROJECTOR")
            assert cfg.training.max_steps == 5000
            assert cfg.training.scheduler_type == "cosine"
            assert cfg.training.warmup_steps == 500
            assert cfg.training.learning_rate == 2e-5
            assert cfg.training.lr_connector == 1e-3
            assert cfg.training.lr_vit == 6e-6


def _decoder_overlay():
    return OmegaConf.load(CONF / "decoder" / "time_series_direct.yaml")


def test_forecast_preset_loads_through_training_config_builder(monkeypatch):
    from src.train import build_model_config

    monkeypatch.setenv("HF_HOME", "/tmp/scits-test-hf")
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        cfg = compose(
            config_name="config",
            overrides=["model=prism_qwen3_0_6b_intern_s2_397b_ts_forecast"],
        )
    configured = build_model_config(cfg)

    assert isinstance(configured, ModelConfig)
    assert configured.llm_backbone_id == "Qwen/Qwen3-0.6B"
    assert configured.llm_tokenizer_id == "Qwen/Qwen3-0.6B"
    assert configured.freeze_backbone is True
    assert configured.freeze_encoders is True
    assert configured.ts_projector == "intern_s2_397b"
    assert configured.mask_padded_modality_tokens is True
    assert configured.max_ts_length == 512
    assert configured.ts_encoder_id == (
        "/tmp/scits-test-hf/intern-s2-preview-397b-timeseries/model.safetensors"
    )
    assert configured.decoder_configs["time_series"]["generator"]["horizon"] == 720


def test_overlay_preserves_referenced_intern_s2_input_model():
    """Model fields from the user's pinned 9a2f328 reference stay untouched."""
    base = OmegaConf.create(
        {
            "backbone_id": "Qwen/Qwen3-0.6B",
            "tokenizer_id": "Qwen/Qwen3-0.6B",
            "modalities": ["text", "time_series"],
            "freeze_backbone": True,
            "freeze_encoders": True,
            "freeze_vit": True,
            "d_text": 1024,
            "is_timeseries": True,
            "ts_variates": 1,
            "ts_projector": "intern_s2_397b",
            "ts_encoder_id": (
                "${oc.env:HF_HOME}/intern-s2-preview-397b-timeseries/model.safetensors"
            ),
            "ts_load_pretrained": True,
            "d_ts": 4096,
            "max_ts_length": 512,
            "is_interleaved_qa": False,
            "normalize_ts_in_encoder": False,
            "projector_hidden_mult": 1,
            "projector_num_layers": 2,
        }
    )
    before = OmegaConf.to_container(base, resolve=False)
    merged = OmegaConf.to_container(OmegaConf.merge(base, _decoder_overlay()), resolve=False)
    assert {key: merged[key] for key in before} == before
    assert set(merged) - set(before) == {
        "output_decoders", "decoder_configs", "decoder_loss_weights"
    }
    assert merged["output_decoders"] == ["text", "time_series"]
    preset = OmegaConf.to_container(
        OmegaConf.load(CONF / "model" / "prism_qwen3_0_6b_intern_s2_397b_ts_forecast.yaml"),
        resolve=False,
    )
    expected_preset_input = dict(before)
    expected_preset_input.pop("freeze_vit")
    expected_preset_input["ts_variates"] = 10
    expected_preset_input["normalize_ts_in_encoder"] = True
    assert {key: preset[key] for key in expected_preset_input} == expected_preset_input
    assert "freeze_vit" not in preset
    overlay_decoder = merged["decoder_configs"]["time_series"]
    preset_decoder = preset["decoder_configs"]["time_series"]
    assert preset_decoder["readout"] == overlay_decoder["readout"]
    assert preset_decoder["bridge"] == {"type": "identity", "output_dim": 1024}
    assert preset_decoder["generator"] == {
        **overlay_decoder["generator"],
        "horizon": 720,
        "num_vars": 10,
    }


@pytest.mark.parametrize("preset, backbone, width, mask_padded", [
    ("prism_qwen3_0_6b_intern_s2_397b_ts_forecast", "Qwen/Qwen3-0.6B", 1024, True),
    ("prism_olmo1b_intern_s2_397b_ts_forecast", "allenai/OLMo-1B-0724-hf", 2048, False),
])
def test_complete_forecast_preset_composes_nested_connector_contract(
    preset, backbone, width, mask_padded
):
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        merged = compose(
            config_name="config",
            overrides=[f"model={preset}"],
        )
    from src.decoders import TimeSeriesDecoder

    decoder = TimeSeriesDecoder(
        merged.model.d_text,
        **OmegaConf.to_container(merged.model.decoder_configs.time_series),
    )
    assert merged.model.backbone_id == backbone
    assert merged.model.tokenizer_id == backbone
    assert merged.model.d_text == width
    assert merged.model.freeze_backbone is True
    assert merged.model.freeze_encoders is True
    assert merged.model.mask_padded_modality_tokens is mask_padded
    assert merged.model.ts_variates == 10
    assert merged.model.ts_projector == "intern_s2_397b"
    assert merged.model.output_decoders == ["text", "time_series"]
    assert decoder.horizon == 720
    assert decoder.num_vars == 10
    assert decoder.conditioning_contract()["bridge"] == {
        "type": "identity", "input_dim": width, "output_dim": width,
    }
    assert sum(parameter.numel() for parameter in decoder.parameters()) == (width + 1) * 720 * 10 * 3


def test_forecast_statistics_accept_dataset_maximum_channel_width():
    from src.decoders.time_series import TimeSeriesDecoder
    from src.model import UnifiedTransformer

    decoder = TimeSeriesDecoder(4, horizon=720, num_vars=10)
    model = SimpleNamespace(decoders={"time_series": decoder})
    history_mean = torch.arange(10, dtype=torch.float32).unsqueeze(0)
    history_scale = torch.ones_like(history_mean)

    statistics = UnifiedTransformer._forecast_statistics_kwargs(
        model,
        {
            "time_series_history_mean": history_mean,
            "time_series_history_scale": history_scale,
        },
    )

    torch.testing.assert_close(statistics["history_mean"], history_mean)
    torch.testing.assert_close(statistics["history_scale"], history_scale)
    _, loss = decoder(
        torch.zeros(1, 4),
        targets=torch.zeros(1, 2, 10),
        target_mask=torch.ones(1, 2, 10, dtype=torch.bool),
        **statistics,
    )
    assert loss is not None and torch.isfinite(loss)


@pytest.mark.parametrize("input_fields, expected", [
    ({"ts_projector": "intern_s2_397b", "ts_forecast_horizon": 24},
     {"ts_projector": "intern_s2_397b", "ts_forecast_horizon": 24}),
        ({"mask_padded_modality_tokens": True}, {"mask_padded_modality_tokens": True}),
        ({}, {"ts_projector": "linear", "ts_forecast_horizon": 96,
            "mask_padded_modality_tokens": False}),
])
def test_train_constructor_forwards_time_series_selection_and_horizon(input_fields, expected):
    """Evaluate the actual keyword expressions without importing training jobs.

    A missing wire-through previously silently replaced an Intern-S2 selection
    with the dataclass's linear default. Testing the expressions also checks
    legacy config fallback values rather than only grepping field names.
    """
    source_path = CONF.parent / "train.py"
    source = ast.parse(source_path.read_text())
    constructors = [
        node for node in ast.walk(source)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "ModelConfig"
    ]
    assert len(constructors) == 1
    keywords = {keyword.arg: keyword.value for keyword in constructors[0].keywords}
    cfg = OmegaConf.create({"model": input_fields})
    evaluated = {}
    for key in expected:
        assert key in keywords, f"ModelConfig constructor must forward {key}"
        expression = ast.fix_missing_locations(ast.Expression(keywords[key]))
        evaluated[key] = eval(
            compile(expression, str(source_path), "eval"),
            {"__builtins__": {}}, {"cfg": cfg},
        )
    configured = ModelConfig(modalities=["text"], **evaluated)
    assert {key: getattr(configured, key) for key in expected} == expected


def test_intern_s2_397b_preset_selects_vendored_encoder_and_checkpoint(monkeypatch):
    """The forecast preset selects the vendored 397B encoder without fallback."""
    import transformers
    from packaging.version import Version

    if Version(transformers.__version__) < Version("5.2.0"):
        pytest.skip(
            "Intern-S2 preview needs transformers>=5.2.0; "
            f"found {transformers.__version__}"
        )

    import src.encoders.time_series as time_series_module

    monkeypatch.setenv("HF_HOME", "/tmp/scits-test-hf")
    preset = OmegaConf.load(CONF / "model" / "prism_qwen3_0_6b_intern_s2_397b_ts_forecast.yaml")
    loaded = {}

    class _StubEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(out_hidden_size=4096)

    def _load(checkpoint, **kwargs):
        loaded["checkpoint"] = checkpoint
        loaded.update(kwargs)
        return _StubEncoder()

    monkeypatch.setattr(time_series_module, "_load_intern_s2_model", _load)
    monkeypatch.setattr(
        time_series_module.TimeSeriesEncoder,
        "_probe_intern_s2_397b_tokens",
        lambda _self: 23,
    )
    encoder = time_series_module.TimeSeriesEncoder(
        encoder_type=preset.ts_projector,
        num_vars=preset.ts_variates,
        d_ts=preset.d_ts,
        model_name=preset.ts_encoder_id,
        max_ts_length=preset.max_ts_length,
        load_pretrained=preset.ts_load_pretrained,
    )

    assert encoder.encoder_type == "intern_s2_397b"
    assert encoder.num_vars == 10
    assert encoder.hidden_dim == 4096
    assert encoder.tokens_per_instance() == 23
    assert loaded == {
        "checkpoint": "/tmp/scits-test-hf/intern-s2-preview-397b-timeseries/model.safetensors",
        "package": "src.encoders.intern_s2_preview_397b",
        "load_pretrained": True,
    }


def test_hydra_decoder_group_preserves_selected_input_model():
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        base = compose(config_name="config", overrides=["model=prism_qwen3_0_6b_image_only"])
        merged = compose(
            config_name="config",
            overrides=["model=prism_qwen3_0_6b_image_only", "+decoder=time_series_direct"],
        )
    base_model = OmegaConf.to_container(base.model, resolve=False)
    merged_model = OmegaConf.to_container(merged.model, resolve=False)
    assert {key: merged_model[key] for key in base_model} == base_model
    assert "decoder" not in merged  # The group is packaged into model, not a sibling.
    assert merged_model["output_decoders"] == ["text", "time_series"]
    assert merged_model["decoder_configs"]["time_series"]["generator"]["horizon"] == 96
    assert merged_model["decoder_configs"]["time_series"]["readout"]["pool"] == "last"
    assert merged_model["decoder_configs"]["time_series"]["bridge"] == {"type": "identity"}


def test_hydra_forecast_options_can_be_overridden():
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        merged = compose(
            config_name="config",
            overrides=[
                "model=prism_qwen3_0_6b_image_only",
                "+decoder=time_series_direct",
                "model.decoder_configs.time_series.generator.horizon=24",
                "model.decoder_configs.time_series.generator.num_vars=3",
                "model.decoder_configs.time_series.readout.pool=mean",
                "model.decoder_loss_weights.time_series=0.25",
            ],
        )
    from src.decoders import TimeSeriesDecoder

    head = TimeSeriesDecoder(1024, **OmegaConf.to_container(merged.model.decoder_configs.time_series))
    prediction, loss = head(torch.zeros(2, 3, 1024), targets=torch.ones(2, 24, 3))
    assert prediction.shape == (2, 24, 3, 3)
    assert loss is not None and torch.isfinite(loss)
    assert merged.model.decoder_loss_weights.time_series == 0.25


@pytest.mark.parametrize("use_model_defaults", [False, True])
def test_real_qwen_width_forecast_routes_targets_and_updates_only_head(offline_hf, monkeypatch, use_model_defaults):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3ForCausalLM"):
        pytest.skip("Qwen3 requires a recent Transformers release")
    from src.model import UnifiedTransformer

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(937)
        qwen_config = transformers.Qwen3Config(
            vocab_size=64,
            hidden_size=1024,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=32,
            attention_dropout=0.0,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=None,
        )
        qwen_config._attn_implementation = "eager"
        backbone = transformers.Qwen3ForCausalLM(qwen_config)
        monkeypatch.setattr(
            transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: backbone
        )
        monkeypatch.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            lambda *a, **kw: SimpleNamespace(pad_token_id=0, eos_token_id=None),
        )
        overlay = OmegaConf.to_container(_decoder_overlay())
        horizon, num_vars = (24, 3) if use_model_defaults else (96, 1)
        if use_model_defaults:
            # Assembly must fill missing nested values from ModelConfig without
            # introducing conflicting flat generator keys or mutating input.
            del overlay["decoder_configs"]["time_series"]["generator"]["horizon"]
            del overlay["decoder_configs"]["time_series"]["generator"]["num_vars"]
        config = ModelConfig(
            modalities=["text"],
            llm_backbone_id="offline-random-qwen3-width-fixture",
            freeze_backbone=True,
            d_model=64,  # Assembly must use the loaded backbone width instead.
            max_merged_seq_length=32,
            ts_forecast_horizon=horizon,
            ts_variates=num_vars,
            **overlay,
        )
        model = UnifiedTransformer(config).eval()
        if use_model_defaults:
            assert "horizon" not in config.decoder_configs["time_series"]["generator"]
            assert "num_vars" not in config.decoder_configs["time_series"]["generator"]

    head = model.decoders["time_series"]
    assert head.head.in_features == 1024
    assert head.head.out_features == horizon * num_vars * 3
    assert head.conditioning_contract()["generator"]["horizon"] == horizon
    assert head.conditioning_contract()["generator"]["num_vars"] == num_vars
    assert all(not parameter.requires_grad for parameter in backbone.parameters())
    assert all(
        name.startswith("decoders.time_series.")
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )

    inputs = {
        "text": torch.tensor([[0, 4, 5], [6, 7, 8]]),
        "text_attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]]),
        "time_series_target_mask": torch.ones(2, horizon, num_vars, dtype=torch.bool),
    }
    inputs["time_series_target_mask"][:, -1, :] = False
    initial = model.forward_outputs(
        inputs,
        targets={"time_series": torch.zeros(2, horizon, num_vars)},
        requested_outputs=["time_series"],
    )
    changed_target = model.forward_outputs(
        inputs,
        targets={"time_series": torch.full((2, horizon, num_vars), 100.0)},
        requested_outputs=["time_series"],
    )
    assert set(initial.predictions) == {"time_series"}
    assert set(initial.losses) == {"time_series"}
    assert initial.predictions["time_series"].shape == (2, horizon, num_vars, 3)
    assert initial.loss is not None and torch.isfinite(initial.loss)
    torch.testing.assert_close(
        initial.predictions["time_series"], changed_target.predictions["time_series"],
        atol=0, rtol=0,
    )
    assert not torch.isclose(initial.loss, changed_target.loss)

    generated = model.predict(inputs, requested_outputs=["time_series"])
    assert generated.loss is None
    assert generated.predictions["time_series"].shape == (2, horizon, num_vars)
    torch.testing.assert_close(
        generated.predictions["time_series"], initial.predictions["time_series"][..., 1]
    )

    backbone_before = {key: value.clone() for key, value in backbone.state_dict().items()}
    head_before = head.head.weight.detach().clone()
    optimizer = torch.optim.SGD(head.parameters(), lr=1e-3)
    optimizer.zero_grad()
    initial.loss.backward()
    assert head.head.weight.grad is not None
    assert torch.isfinite(head.head.weight.grad).all()
    assert torch.count_nonzero(head.head.weight.grad) > 0
    assert all(parameter.grad is None for parameter in backbone.parameters())
    optimizer.step()
    assert not torch.equal(head.head.weight, head_before)
    for key, value in backbone.state_dict().items():
        torch.testing.assert_close(value, backbone_before[key], atol=0, rtol=0)
