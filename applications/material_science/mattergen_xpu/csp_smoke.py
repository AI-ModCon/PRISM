"""Exercise a randomly initialized ALM Edit-style CSP loss on one staged record."""

import argparse
import copy
import hashlib
import json
import math
import os
import tarfile
from pathlib import Path

import hydra
import torch
from ase.data import atomic_numbers
from hydra.utils import instantiate
from omegaconf import open_dict

from mattergen.common.data.chemgraph import ChemGraph
from mattergen.common.data.collate import collate
from mattergen.common.utils.globals import MODELS_PROJECT_ROOT


def build_csp_model(checkpoint_dir, checkpoint_sha256, *, full, ipa_mode, ipa_scale, random_bridge, device):
    """Build the ALM Edit-style CSP diffusion module in training mode on ``device``.

    Returns the module, its producer-consumer bridge, the conditioning length and
    the LLM width. With a checkpoint, only the CSP backbone is loaded; the bridge
    and conditioning adapters are newly initialized.
    """
    os.environ["IPA_INIT_MODE"] = ipa_mode
    os.environ["IPA_C_SCALE"] = str(ipa_scale)
    hidden = 512 if full else 32
    llm_hidden = 2048 if full else 32
    queries = 16 if full else 4
    context = 128 if full else 2
    source_len = context + 8 if full else 6

    config_dir = Path(checkpoint_dir).resolve() if checkpoint_dir else MODELS_PROJECT_ROOT / "conf"
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        cfg = hydra.compose(config_name="config" if checkpoint_dir else "default")
    dm = cfg.lightning_module.diffusion_module
    with open_dict(cfg):
        dm.model._target_ = "mattergen.adapter.GemNetTAdapter"
        dm.model.hidden_dim = hidden
        if not checkpoint_dir:
            dm.model.denoise_atom_types = False
        dm.model.gemnet._target_ = "mattergen.common.gemnet.gemnet_ctrl.GemNetTCtrl"
        dm.model.gemnet.num_blocks = 4 if full else 2
        if not checkpoint_dir:
            # Smaller graphs keep the random-weight feasibility smoke fast. A
            # checkpoint keeps its trained limits: truncation near-ties can
            # select different edges on CPU and XPU, and a changed cap differs
            # from pretraining.
            dm.model.gemnet.max_neighbors = 12
            dm.model.gemnet.max_cell_images_per_dim = 3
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
                    "hidden_dim": hidden, "K": queries,
                },
                "conditional_embedding_module": {
                    "_target_": "bridge.AtomsMapperProducerConsumer",
                    "hidden_dim": llm_hidden, "out_dim": hidden, "num_queries": queries,
                    "depth": 2 if full else 1, "n_heads": 8 if full else 4,
                    "source_len": source_len, "n_context": context,
                },
                "scaler": {"_target_": "torch.nn.Identity"},
            }
        }
        dm.pre_corruption_fn.p_unconditional = 0.0
        if not checkpoint_dir:
            dm.loss_fn.include_atomic_numbers = False
            del dm.loss_fn.weights.atomic_numbers
            dm.corruption.discrete_corruptions = {}

    model = instantiate(dm)
    if checkpoint_dir:
        ckpt_path = config_dir / "lightning_logs/version_0/checkpoints/last.ckpt"
        digest = hashlib.sha256()
        with ckpt_path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != checkpoint_sha256:
            raise ValueError(f"CSP checkpoint SHA-256 mismatch: {digest.hexdigest()}")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        prefix = "diffusion_module."
        state = {
            key[len(prefix):]: value for key, value in checkpoint["state_dict"].items()
            if key.startswith(prefix)
        }
        if len(state) != len(checkpoint["state_dict"]):
            raise ValueError("Unexpected checkpoint keys outside the diffusion module")
        result = model.load_state_dict(state, strict=False)
        allowed = (
            "model.property_embeddings_adapt.", "model.gemnet.cond_adapt_layers.",
            "model.gemnet.cond_mixin_layers.", "model.gemnet.bridge_gate",
            "model.gemnet.tenc_fuse_mlp.", "model.gemnet.tenc_fuse_ln.",
            "model.gemnet.tenc_encoding.",
        )
        if result.unexpected_keys or any(not key.startswith(allowed) for key in result.missing_keys):
            raise ValueError(
                f"Incompatible CSP checkpoint: missing={result.missing_keys}, "
                f"unexpected={result.unexpected_keys}"
            )
        print("loaded_csp_tensors", len(state), "new_adapter_tensors", len(result.missing_keys), flush=True)
        del checkpoint, state
    # Move before the bridge reinitialization so it draws from the device RNG.
    model = model.to(device).train()
    bridge = model.model.property_embeddings_adapt["alm_embedding"].conditional_embedding_module
    if random_bridge:
        torch.nn.init.normal_(bridge.out_proj.weight, std=0.02)
    return model, bridge, source_len, llm_hidden


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", help="Staged ALM CSP training tar shard")
    parser.add_argument("--full-size", action="store_true", help="Use 2048/512 widths and four blocks")
    parser.add_argument("--checkpoint-dir", help="Local released CSP backbone directory")
    parser.add_argument("--checkpoint-sha256", help="Expected SHA-256 of the CSP checkpoint")
    init_group = parser.add_mutually_exclusive_group()
    init_group.add_argument(
        "--upstream-init", action="store_true",
        help="Use ALM's default zero producer projection and IPA mode A",
    )
    init_group.add_argument(
        "--train-init", action="store_true",
        help="Test zero producer projection with IPA mode C across an optimizer step",
    )
    parser.add_argument(
        "--compare-cpu", action="store_true",
        help="Compare loss and input gradients using identical CPU-generated corruption",
    )
    parser.add_argument("--ipa-scale", type=float, help="Override the IPA mode C initialization scale")
    args = parser.parse_args()

    if args.compare_cpu and args.train_init:
        parser.error("--compare-cpu cannot be combined with --train-init")
    if args.ipa_scale is not None and (not math.isfinite(args.ipa_scale) or args.ipa_scale <= 0):
        parser.error("--ipa-scale must be finite and positive")
    if bool(args.checkpoint_dir) != bool(args.checkpoint_sha256):
        parser.error("--checkpoint-dir and --checkpoint-sha256 must be provided together")
    if args.checkpoint_dir and not args.full_size:
        parser.error("--checkpoint-dir requires --full-size")
    if not torch.xpu.is_available():
        raise RuntimeError("The CSP smoke requires an available XPU")
    # Force nonzero adapter and bridge weights for a gradient-connectivity test.
    # These are not the upstream training initialization.
    scale = args.ipa_scale if args.ipa_scale is not None else (0.001 if args.train_init else 0.1)
    torch.manual_seed(23)
    full = args.full_size
    model, bridge, source_len, llm_hidden = build_csp_model(
        args.checkpoint_dir, args.checkpoint_sha256, full=full,
        ipa_mode="A" if args.upstream_init else "C", ipa_scale=scale,
        random_bridge=not args.upstream_init and not args.train_init, device="xpu",
    )

    with tarfile.open(args.shard) as archive:
        entry = next(m for m in archive if m.isfile() and m.name.endswith(".json"))
        record = json.load(archive.extractfile(entry))["record"]
    atoms = record["atoms_struct"]
    cell = torch.tensor(atoms["lattice_mat"], dtype=torch.float32)
    coords = torch.tensor(atoms["coords"], dtype=torch.float32)
    frac = torch.linalg.solve(cell.T, coords.T).T if atoms["cartesian"] else coords
    graph = ChemGraph(
        atomic_numbers=torch.tensor([atomic_numbers[e] for e in atoms["elements"]]),
        pos=frac.remainder(1.0),
        cell=cell.unsqueeze(0),
        num_atoms=torch.tensor([len(atoms["elements"])]),
    )
    batch = collate([graph]).to("xpu")
    initial_embedding = torch.randn(1, source_len, llm_hidden)
    embedding = initial_embedding.to("xpu").requires_grad_()
    batch["alm_embedding"] = embedding

    if args.compare_cpu:
        cpu_model = copy.deepcopy(model).cpu()
        cpu_batch = collate([graph])
        cpu_embedding = initial_embedding.clone().requires_grad_()
        cpu_batch["alm_embedding"] = cpu_embedding
        noisy_cpu, timestep = cpu_model._corrupt_batch(cpu_batch)
        cpu_model._corrupt_batch = lambda x: (x.replace(
            pos=noisy_cpu.pos, cell=noisy_cpu.cell,
        ), timestep)
        noisy_pos, noisy_cell, xpu_timestep = (
            noisy_cpu.pos.to("xpu"), noisy_cpu.cell.to("xpu"), timestep.to("xpu")
        )
        model._corrupt_batch = lambda x: (x.replace(
            pos=noisy_pos, cell=noisy_cell,
        ), xpu_timestep)
        cpu_loss, _ = cpu_model.calc_loss(cpu_batch)
        cpu_loss.backward()

    loss, metrics = model.calc_loss(batch)
    loss.backward()
    bridge_grad = bridge.out_proj.weight.grad
    mixin_grad = model.model.gemnet.cond_mixin_layers["alm_embedding"][0].weight.grad
    print(
        "bridge_projection_grad_max", None if bridge_grad is None else bridge_grad.abs().max().item(),
        "first_mixin_grad_max", None if mixin_grad is None else mixin_grad.abs().max().item(),
    )
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite diffusion loss: {loss}")
    if args.train_init:
        if bridge_grad is None or not torch.isfinite(bridge_grad).all() or bridge_grad.abs().max() == 0:
            raise RuntimeError("Zero or non-finite initial producer projection gradient")
        if embedding.grad is None or not torch.isfinite(embedding.grad).all():
            raise RuntimeError("Missing or non-finite initial conditioning gradient")
        print("initial_embedding_grad_max", embedding.grad.abs().max().item())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        embedding.grad = None
        loss, metrics = model.calc_loss(batch)
        loss.backward()
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite diffusion loss: {loss}")
    if embedding.grad is None or not torch.isfinite(embedding.grad).all():
        raise RuntimeError("Missing or non-finite conditioning gradient")
    grad_max = embedding.grad.abs().max().item()
    if grad_max == 0:
        raise RuntimeError("Conditioning gradient is zero")
    if args.compare_cpu:
        torch.testing.assert_close(loss.cpu(), cpu_loss, rtol=2e-2, atol=1e-4)
        torch.testing.assert_close(embedding.grad.cpu(), cpu_embedding.grad, rtol=1e-1, atol=1e-8)
        print("cpu_loss", cpu_loss.item(), "cpu_embedding_grad_max", cpu_embedding.grad.abs().max().item())
    print("record", record["row_id"], "atoms", len(atoms["elements"]))
    print("full_size", full, "embedding_shape", tuple(embedding.shape), "ipa_scale", scale)
    print("loss", loss.item(), "embedding_grad_max", grad_max)
    print("metrics", sorted(metrics))


if __name__ == "__main__":
    main()
