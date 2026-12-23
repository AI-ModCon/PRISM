"""CPU unit tests for MatterGenBackend and CrystalDecoder with a stub diffusion module."""

from __future__ import annotations

import hashlib

import pytest
import torch
import torch.nn as nn

from src.config import ModelConfig
from src.decoders import DECODERS, CrystalDecoder, DecoderCondition, MatterGenBackend
from src.model import UnifiedTransformer
from src.training.freeze_policy import resolve_omnimodal_freeze_policy

pytestmark = pytest.mark.unit


class _StubDiffusionModule(nn.Module):
    """Minimal MatterGen-like module with CSP backbone + adapter/bridge namespaces."""

    def __init__(self, cond_dim: int = 8):
        super().__init__()
        self.model = nn.Module()
        self.model.csp_core = nn.Linear(cond_dim, cond_dim)
        self.model.property_embeddings_adapt = nn.Linear(cond_dim, cond_dim)
        self.model.gemnet = nn.Module()
        self.model.gemnet.cond_adapt_layers = nn.Linear(cond_dim, cond_dim)
        self.last_batch = None

    def calc_loss(self, batch):
        self.last_batch = batch
        emb = batch["alm_embedding"]
        out = self.model.gemnet.cond_adapt_layers(
            self.model.property_embeddings_adapt(emb) + self.model.csp_core(emb)
        )
        loss = (out - batch["target"]).square().mean()
        return loss, {"diffusion_loss": loss.detach()}

    def sample(self, conditioning, *, num_samples: int = 1):
        return [f"CIF-{i}-{tuple(conditioning.shape)}" for i in range(num_samples)]


def test_mattergen_backend_lazy_preflight_manifest_and_freeze_policy(tmp_path):
    ckpt_dir = tmp_path / "csp"
    ckpt_file = ckpt_dir / "lightning_logs/version_0/checkpoints/last.ckpt"
    ckpt_file.parent.mkdir(parents=True)
    (ckpt_dir / "config.yaml").write_text("max_neighbors: 50\n")
    ckpt_file.write_bytes(b"stub-csp-checkpoint")
    expected_sha = hashlib.sha256(b"stub-csp-checkpoint").hexdigest()

    backend = MatterGenBackend(
        checkpoint_dir=ckpt_dir,
        checkpoint_sha256=expected_sha,
        conditioning_dim=8,
        context_tokens=2,
        num_atom_tokens=4,
    )
    assert backend.diffusion_module is None
    preflight = backend.preflight()
    assert preflight["ok"] is True
    assert preflight["provenance"]["ipa_init_mode"] == "C"
    assert preflight["provenance"]["ipa_c_scale"] == 0.001
    assert preflight["provenance"]["loaded"] is False

    manifest = backend.checkpoint_manifest()
    assert manifest["checkpoint_sha256"] == expected_sha
    assert len(manifest["config_sha256"]) == 64

    # Corrupt SHA-256 fails fast.
    bad_backend = MatterGenBackend(checkpoint_dir=ckpt_dir, checkpoint_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bad_backend.checkpoint_manifest()


def test_crystal_decoder_live_gradient_flow_freeze_and_generate():
    assert DECODERS["crystal"] is CrystalDecoder
    stub = _StubDiffusionModule(cond_dim=8)
    backend = MatterGenBackend(
        conditioning_dim=8,
        context_tokens=2,
        num_atom_tokens=4,
        diffusion_module=stub,
    )
    decoder = CrystalDecoder(
        d_model=8,
        atom_token_ids=[10, 11, 12, 13],
        context_tokens=2,
        backend=backend,
    )
    default_dec = CrystalDecoder(
        d_model=8,
        atom_token_ids=[10, 11, 12, 13],
        context_tokens=2,
        bridge_out_proj_init_std=0.02,
    )
    assert default_dec.backend.bridge_out_proj_init_std == pytest.approx(0.02)
    decoder.configure_training(train_diffusion=False)
    # CSP backbone frozen; bridge & conditioning adapters trainable.
    assert not any(p.requires_grad for p in stub.model.csp_core.parameters())
    assert all(p.requires_grad for p in stub.model.property_embeddings_adapt.parameters())
    assert all(p.requires_grad for p in stub.model.gemnet.cond_adapt_layers.parameters())

    hidden = torch.randn(1, 8, 8, requires_grad=True)
    token_ids = torch.tensor([[1, 2, 3, 4, 10, 11, 12, 13]])
    mask = torch.ones(1, 8, dtype=torch.bool)
    cond = DecoderCondition(hidden_states=hidden, attention_mask=mask, token_ids=token_ids)

    _, loss = decoder.forward_condition(cond, targets={"target": torch.zeros(1, 6, 8)})
    assert torch.isfinite(loss)
    assert stub.last_batch["alm_embedding"].requires_grad
    loss.backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0
    assert stub.model.csp_core.weight.grad is None
    assert stub.model.property_embeddings_adapt.weight.grad.abs().sum() > 0

    samples = decoder.generate_condition(cond, num_samples=2)
    assert samples == ["CIF-0-(1, 6, 8)", "CIF-1-(1, 6, 8)"]


def test_unified_transformer_assembles_crystal_decoder_lazily(offline_hf):
    cfg = ModelConfig(
        modalities=["text"],
        llm_backbone_id=None,
        output_decoders=["text", "crystal"],
        decoder_configs={"crystal": {"atom_token_ids": [10, 11, 12, 13], "context_tokens": 2}},
        d_model=16,
        d_text=16,
        num_layers=1,
        num_heads=2,
        num_experts=2,
        vocab_size=64,
    )
    model = UnifiedTransformer(cfg)
    assert isinstance(model.decoders["crystal"], CrystalDecoder)
    assert model.decoders["crystal"].backend.diffusion_module is None
    assert model.decoders["crystal"].configure_training(train_diffusion=False) is model.decoders["crystal"]
