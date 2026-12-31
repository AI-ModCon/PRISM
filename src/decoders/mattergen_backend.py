"""Lazy MatterGen CSP diffusion backend for ALM Edit crystal generation."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

DEFAULT_CHECKPOINT_SHA256 = (
    "cfd81a894a7c0158bfe214d0edc0c82258be70c2642b587920ac525b77d89fe8"
)
DEFAULT_IPA_INIT_MODE = "C"
DEFAULT_IPA_C_SCALE = 0.001

# Parameter prefixes belonging to the newly initialized producer-consumer bridge,
# timestep fusion, and conditioning adapters (distinct from the pretrained CSP
# backbone tensors).
ADAPTER_KEY_PREFIXES = (
    "model.property_embeddings_adapt.",
    "model.gemnet.cond_adapt_layers.",
    "model.gemnet.cond_mixin_layers.",
    "model.gemnet.bridge_gate",
    "model.gemnet.tenc_fuse_mlp.",
    "model.gemnet.tenc_fuse_ln.",
    "model.gemnet.tenc_encoding.",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class MatterGenBackend(nn.Module):
    """Pretrained CSP MatterGen backend with a trainable ALM Edit bridge.

    Follows the ``OmniGen2Backend`` lazy-load contract: MatterGen is not
    imported and weights are not loaded until ``ensure_loaded()`` is called.
    By default (``train_diffusion=False``), the pretrained CSP backbone stays
    frozen while the newly initialized producer-consumer bridge and
    conditioning adapters remain trainable.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path | None = None,
        checkpoint_sha256: str = DEFAULT_CHECKPOINT_SHA256,
        conditioning_dim: int = 2048,
        hidden_dim: int = 512,
        num_queries: int = 16,
        bridge_depth: int = 2,
        bridge_heads: int = 8,
        context_tokens: int = 128,
        num_atom_tokens: int = 8,
        ipa_init_mode: str = DEFAULT_IPA_INIT_MODE,
        ipa_c_scale: float = DEFAULT_IPA_C_SCALE,
        bridge_out_proj_init_std: float = 0.0,
        diffusion_module: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if type(conditioning_dim) is not int or conditioning_dim < 1:
            raise ValueError("conditioning_dim must be a positive integer")
        if type(hidden_dim) is not int or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        if type(context_tokens) is not int or context_tokens < 0:
            raise ValueError("context_tokens must be a nonnegative integer")
        if type(num_atom_tokens) is not int or num_atom_tokens < 1:
            raise ValueError("num_atom_tokens must be a positive integer")
        if ipa_init_mode not in ("A", "B", "C"):
            raise ValueError(f"ipa_init_mode must be 'A', 'B', or 'C'; got {ipa_init_mode!r}")
        if (
            isinstance(ipa_c_scale, bool)
            or not isinstance(ipa_c_scale, (int, float))
            or not math.isfinite(ipa_c_scale)
            or ipa_c_scale <= 0
        ):
            raise ValueError(f"ipa_c_scale must be finite and positive, got {ipa_c_scale!r}")

        self.checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
        self.checkpoint_sha256 = checkpoint_sha256
        self.conditioning_dim = conditioning_dim
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.bridge_depth = bridge_depth
        self.bridge_heads = bridge_heads
        self.context_tokens = context_tokens
        self.num_atom_tokens = num_atom_tokens
        self.source_len = context_tokens + num_atom_tokens
        self.ipa_init_mode = ipa_init_mode
        self.ipa_c_scale = float(ipa_c_scale)
        self.bridge_out_proj_init_std = float(bridge_out_proj_init_std)

        self.register_buffer("_placement", torch.empty(0), persistent=False)
        self._diffusion_module: nn.Module | None = diffusion_module
        self._train_diffusion = False
        self._checkpoint_manifest: dict[str, Any] | None = None
        if self._diffusion_module is not None:
            self._apply_training_policy()

    @property
    def train_diffusion(self) -> bool:
        return self._train_diffusion

    @property
    def diffusion_module(self) -> nn.Module | None:
        return self._diffusion_module

    def configure_training(self, *, train_diffusion: bool = False) -> MatterGenBackend:
        """Freeze or unfreeze the pretrained CSP backbone; keep bridge/adapters trainable."""
        if type(train_diffusion) is not bool:
            raise TypeError("train_diffusion must be bool")
        self._train_diffusion = train_diffusion
        self._apply_training_policy()
        return self

    def _apply_training_policy(self) -> None:
        if self._diffusion_module is None:
            return
        if self._train_diffusion:
            self._diffusion_module.requires_grad_(True)
            return
        for name, param in self._diffusion_module.named_parameters():
            param.requires_grad = name.startswith(ADAPTER_KEY_PREFIXES)

    def provenance(self) -> dict[str, Any]:
        return {
            "backend": "mattergen_csp_alm_edit",
            "checkpoint_dir": None if self.checkpoint_dir is None else str(self.checkpoint_dir),
            "checkpoint_sha256": self.checkpoint_sha256,
            "conditioning_dim": self.conditioning_dim,
            "hidden_dim": self.hidden_dim,
            "source_len": self.source_len,
            "ipa_init_mode": self.ipa_init_mode,
            "ipa_c_scale": self.ipa_c_scale,
            "bridge_out_proj_init_std": self.bridge_out_proj_init_std,
            "training_scope": (
                "bridge_and_full_diffusion"
                if self._train_diffusion
                else "bridge_and_adapters_only"
            ),
            "loaded": self._diffusion_module is not None,
            "device_type": self._placement.device.type,
        }

    def preflight(self) -> dict[str, Any]:
        """Validate checkpoint directory and files without importing MatterGen."""
        errors: list[str] = []
        if self._diffusion_module is None:
            if self.checkpoint_dir is None:
                errors.append("checkpoint_dir is not configured")
            else:
                if not self.checkpoint_dir.is_dir():
                    errors.append(f"checkpoint_dir does not exist: {self.checkpoint_dir}")
                else:
                    cfg = self.checkpoint_dir / "config.yaml"
                    ckpt = self.checkpoint_dir / "lightning_logs/version_0/checkpoints/last.ckpt"
                    if not cfg.is_file():
                        errors.append(f"missing CSP config.yaml: {cfg}")
                    if not ckpt.is_file():
                        errors.append(f"missing CSP checkpoint: {ckpt}")
        return {"ok": not errors, "errors": errors, "provenance": self.provenance()}

    def checkpoint_manifest(self) -> dict[str, Any]:
        """Return verified SHA-256 digests of the CSP checkpoint and config."""
        if self._checkpoint_manifest is not None:
            return dict(self._checkpoint_manifest)
        if self.checkpoint_dir is None:
            raise RuntimeError("checkpoint_manifest requires checkpoint_dir")
        cfg_path = self.checkpoint_dir / "config.yaml"
        ckpt_path = self.checkpoint_dir / "lightning_logs/version_0/checkpoints/last.ckpt"
        ckpt_sha = _sha256_file(ckpt_path)
        if self.checkpoint_sha256 and ckpt_sha != self.checkpoint_sha256:
            raise ValueError(
                f"CSP checkpoint SHA-256 mismatch: expected {self.checkpoint_sha256}, got {ckpt_sha}"
            )
        self._checkpoint_manifest = {
            "checkpoint_dir": str(self.checkpoint_dir.resolve()),
            "config_sha256": _sha256_file(cfg_path),
            "checkpoint_sha256": ckpt_sha,
            "ipa_init_mode": self.ipa_init_mode,
            "ipa_c_scale": self.ipa_c_scale,
        }
        return dict(self._checkpoint_manifest)

    def _load(self) -> None:
        if self.checkpoint_dir is None:
            raise RuntimeError("MatterGenBackend requires checkpoint_dir to load weights")
        self.checkpoint_manifest()
        import hydra
        from hydra.utils import instantiate
        from mattergen.common.utils import globals as _mattergen_globals  # noqa: F401
        from omegaconf import open_dict

        os.environ["IPA_INIT_MODE"] = self.ipa_init_mode
        os.environ["IPA_C_SCALE"] = str(self.ipa_c_scale)

        config_dir = self.checkpoint_dir.resolve()
        # src/train.py runs under @hydra.main, so GlobalHydra is already
        # initialized. Temporarily swap it out and restore after composing.
        gh = hydra.core.global_hydra.GlobalHydra.instance()
        saved_hydra = gh.hydra
        gh.clear()
        try:
            with hydra.initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
                cfg = hydra.compose(config_name="config")
        finally:
            gh.clear()
            if saved_hydra is not None:
                gh.initialize(saved_hydra)
        dm = cfg.lightning_module.diffusion_module
        with open_dict(cfg):
            # Preserve the checkpoint's trained graph limits (max_neighbors=50,
            # max_cell_images_per_dim=5); lowering them causes CPU/XPU edge
            # divergence on near-tied distances.
            dm.model._target_ = "mattergen.adapter.GemNetTAdapter"
            dm.model.hidden_dim = self.hidden_dim
            dm.model.gemnet._target_ = "mattergen.common.gemnet.gemnet_ctrl.GemNetTCtrl"
            dm.model.gemnet.condition_on_adapt = ["alm_embedding"]
            dm.model.gemnet.cond_adapt_use_ipa = ["alm_embedding"]
            dm.model.gemnet.cond_adapt_n_heads = 4
            dm.model.gemnet.bridge_tenc_fuse = True
            dm.model.property_embeddings_adapt = {
                "alm_embedding": {
                    "_target_": "mattergen.property_embeddings.PropertyEmbedding",
                    "name": "alm_embedding",
                    "unconditional_embedding_module": {
                        "_target_": "mattergen.property_embeddings.EmbeddingSequence",
                        "hidden_dim": self.hidden_dim,
                        "K": self.num_queries,
                    },
                    "conditional_embedding_module": {
                        "_target_": "src.connectors.alm_bridge.AtomsMapperProducerConsumer",
                        "hidden_dim": self.conditioning_dim,
                        "out_dim": self.hidden_dim,
                        "num_queries": self.num_queries,
                        "depth": self.bridge_depth,
                        "n_heads": self.bridge_heads,
                        "source_len": self.source_len,
                        "n_context": self.context_tokens,
                        "out_proj_init_std": self.bridge_out_proj_init_std,
                    },
                    "scaler": {"_target_": "torch.nn.Identity"},
                }
            }
            dm.pre_corruption_fn.p_unconditional = 0.0

        module = instantiate(dm)
        ckpt_path = config_dir / "lightning_logs/version_0/checkpoints/last.ckpt"
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        prefix = "diffusion_module."
        state = {
            key[len(prefix):]: value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith(prefix)
        }
        if len(state) != len(checkpoint["state_dict"]):
            raise ValueError("Unexpected checkpoint keys outside the diffusion module")
        result = module.load_state_dict(state, strict=False)
        if result.unexpected_keys or any(
            not key.startswith(ADAPTER_KEY_PREFIXES) for key in result.missing_keys
        ):
            raise ValueError(
                f"Incompatible CSP checkpoint: missing={result.missing_keys}, "
                f"unexpected={result.unexpected_keys}"
            )
        module = module.to(self._placement.device)
        self._diffusion_module = module
        self._apply_training_policy()

    def ensure_loaded(self) -> MatterGenBackend:
        if self._diffusion_module is None:
            self._load()
        return self

    def _validate_conditioning(self, conditioning: torch.Tensor) -> torch.Tensor:
        if not isinstance(conditioning, torch.Tensor) or conditioning.ndim != 3:
            raise ValueError("MatterGen conditioning must be a 3D tensor (B, source_len, dim)")
        if conditioning.shape[1:] != (self.source_len, self.conditioning_dim):
            raise ValueError(
                f"Expected conditioning shape (B, {self.source_len}, {self.conditioning_dim}), "
                f"got {tuple(conditioning.shape)}"
            )
        if not torch.isfinite(conditioning).all():
            raise ValueError("MatterGen conditioning contains non-finite values")
        return conditioning

    def _prepare_target_batch(self, targets: Any, device: torch.device) -> Any:
        # Already-batched ChemGraph or dict-like batch (e.g. from caller or stub).
        if isinstance(targets, dict) and "frac" not in targets:
            return dict(targets)
        if not isinstance(targets, (list, tuple)):
            return targets
        if not targets:
            raise ValueError("MatterGen targets list must be nonempty")
        if not isinstance(targets[0], dict) or "frac" not in targets[0]:
            return list(targets)

        from mattergen.common.data.chemgraph import ChemGraph
        from mattergen.common.data.collate import collate
        from mattergen.common.data.transform import (
            set_chemical_system_string,
            symmetrize_lattice,
        )

        graphs = [
            set_chemical_system_string(
                symmetrize_lattice(
                    ChemGraph(
                        pos=t["frac"],
                        cell=t["cell"].unsqueeze(0),
                        atomic_numbers=t["atomic_numbers"],
                        num_atoms=torch.tensor([len(t["atomic_numbers"])]),
                    )
                )
            )
            for t in targets
        ]
        return collate(graphs).to(device)

    def training_step(
        self,
        conditioning: torch.Tensor,
        targets: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute live CSP diffusion loss without detaching ``conditioning``."""
        self.ensure_loaded()
        conditioning = self._validate_conditioning(conditioning)
        device = conditioning.device
        batch = self._prepare_target_batch(targets, device)
        # Keep alm_embedding live so gradients flow through the bridge into the LLM.
        batch["alm_embedding"] = conditioning.float()
        assert self._diffusion_module is not None
        loss, _metrics = self._diffusion_module.calc_loss(batch, **kwargs)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite MatterGen diffusion loss: {loss}")
        return loss.detach(), loss

    @torch.no_grad()
    def generate(
        self,
        conditioning: torch.Tensor,
        *,
        num_samples: int = 1,
        atomic_numbers: torch.Tensor | list[int] | None = None,
        diffusion_steps: int = 1000,
        guidance_scale: float = 1.0,
        **kwargs: Any,
    ) -> list[str]:
        """Sample crystal structures conditioned on ``conditioning`` and return CIF strings."""
        if type(num_samples) is not int or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if type(diffusion_steps) is not int or diffusion_steps < 1:
            raise ValueError("diffusion_steps must be a positive integer")
        self.ensure_loaded()
        conditioning = self._validate_conditioning(conditioning)
        assert self._diffusion_module is not None
        sampler = getattr(self._diffusion_module, "sample", None)
        if callable(sampler):
            return sampler(conditioning.float(), num_samples=num_samples, **kwargs)

        if atomic_numbers is None:
            raise ValueError(
                "CSP MatterGen generation requires atomic_numbers (fixed composition)"
            )
        import io
        import hydra
        from ase import Atoms
        from ase.io import write as ase_write
        from mattergen.common.data.chemgraph import ChemGraph
        from mattergen.common.data.collate import collate
        from mattergen.common.utils.globals import DEFAULT_SAMPLING_CONFIG_PATH

        z = (
            atomic_numbers.detach().to(dtype=torch.long).reshape(-1)
            if isinstance(atomic_numbers, torch.Tensor)
            else torch.tensor(atomic_numbers, dtype=torch.long).reshape(-1)
        )
        if z.numel() == 0:
            raise ValueError("atomic_numbers must be nonempty")

        dm = self._diffusion_module
        was_training = dm.training
        dm.eval()
        try:
            class _PLWrap:
                def __init__(self, diffusion_module):
                    self.diffusion_module = diffusion_module
                    self.device = conditioning.device
                    self.hparams = type("H", (), {"diffusion_module": diffusion_module})()

            hydra.core.global_hydra.GlobalHydra.instance().clear()
            with hydra.initialize_config_dir(
                os.path.abspath(str(DEFAULT_SAMPLING_CONFIG_PATH)), version_base="1.1"
            ):
                sampling_cfg = hydra.compose(
                    config_name="csp",
                    overrides=[
                        f"sampler_partial.N={diffusion_steps}",
                        f"sampler_partial.guidance_scale={float(guidance_scale)}",
                    ],
                )
            pc_sampler = hydra.utils.instantiate(sampling_cfg.sampler_partial)(
                pl_module=_PLWrap(dm)
            )
            cond = conditioning.float()
            if cond.shape[0] == 1 and num_samples > 1:
                cond = cond.expand(num_samples, -1, -1).contiguous()
            elif cond.shape[0] != num_samples:
                raise ValueError(
                    f"conditioning batch size {cond.shape[0]} must be 1 or match num_samples={num_samples}"
                )
            n_atoms = int(z.numel())
            graphs = [
                ChemGraph(
                    atomic_numbers=z.cpu(),
                    pos=torch.zeros(n_atoms, 3, dtype=torch.float32),
                    cell=torch.eye(3, dtype=torch.float32).unsqueeze(0) * 5.0,
                    num_atoms=torch.tensor([n_atoms], dtype=torch.long),
                )
                for _ in range(num_samples)
            ]
            batch = collate(graphs).to(conditioning.device)
            batch["alm_embedding"] = cond
            sampled, _ = pc_sampler.sample(batch)

            cifs: list[str] = []
            offset = 0
            counts = sampled.num_atoms.cpu().tolist()
            all_z = sampled.atomic_numbers.cpu().numpy()
            all_pos = sampled.pos.cpu().numpy()
            all_cells = sampled.cell.cpu().numpy()
            for i, count in enumerate(counts):
                atoms = Atoms(
                    numbers=all_z[offset : offset + count],
                    scaled_positions=all_pos[offset : offset + count],
                    cell=all_cells[i],
                    pbc=True,
                )
                offset += count
                buf = io.BytesIO()
                ase_write(buf, atoms, format="cif")
                cifs.append(buf.getvalue().decode("utf-8"))
            return cifs
        finally:
            dm.train(was_training)
