#!/usr/bin/env python3
"""Backpropagate an ALM Edit diffusion loss through OLMo, the readout and CSP MatterGen.

The first valid record of each source forms one batch. Each row's batched
readout positions and states are also checked against the same example run
alone.

This is a connectivity check, not a training recipe: the CSP bridge uses the
smoke test's nonzero initialization, and the trainable set is a smoke default.
"""

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csp_smoke import build_csp_model  # noqa: E402

from mattergen.common.data.chemgraph import ChemGraph  # noqa: E402
from mattergen.common.data.collate import collate  # noqa: E402
from mattergen.common.data.transform import set_chemical_system_string, symmetrize_lattice  # noqa: E402

from src.config import ModelConfig  # noqa: E402
from src.connectors import BackboneFeatures, build_readout  # noqa: E402
from src.data.alm_dataset import ALMEditDataset  # noqa: E402
from src.data.collate import MultimodalCollator  # noqa: E402
from src.model import UnifiedTransformer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, help="ALM Edit source tar; repeatable")
    parser.add_argument(
        "--cache", action="append", default=[],
        help="OrbV3 cache per source, or 'none'; omit entirely if no source has inputs",
    )
    parser.add_argument("--orb-sha256", required=True)
    parser.add_argument("--backbone", required=True, help="Local OLMo checkpoint snapshot")
    parser.add_argument("--csp-dir", required=True, help="Released CSP backbone directory")
    parser.add_argument("--csp-sha256", required=True)
    parser.add_argument("--tokenizer", default="tokenizers/prism-olmo-1b-omnimodal")
    parser.add_argument("--max-crystal-atoms", type=int, default=1792)
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args()
    if not torch.xpu.is_available():
        raise RuntimeError("The ALM Edit smoke requires an available XPU")
    torch.manual_seed(23)

    caches = args.cache or ["none"] * len(args.source)
    if len(caches) != len(args.source):
        parser.error("Give one --cache per --source, using 'none' for buckets without inputs")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    collator = MultimodalCollator(tokenizer)
    examples = []
    for source, cache in zip(args.source, caches):
        dataset = ALMEditDataset(
            [(source, None if cache == "none" else cache)], tokenizer,
            checkpoint_sha256=args.orb_sha256, max_crystal_atoms=args.max_crystal_atoms,
            max_merged_length=args.max_length, rank=0, world_size=1, skip_invalid_targets=True,
        )
        examples.append(next(iter(dataset)))

    def to_xpu(items):
        batch = collator(items)
        targets = batch.pop("crystal_target")
        return {
            key: [item.to("xpu") for item in value] if key == "crystal" else value.to("xpu")
            for key, value in batch.items()
        }, targets

    batch, targets = to_xpu(examples)

    config = ModelConfig(
        modalities=["text", "crystal"],
        is_interleaved_qa=True,
        llm_backbone_id=args.backbone,
        llm_tokenizer_id=args.tokenizer,
        freeze_backbone=True,
        max_crystal_atoms=args.max_crystal_atoms,
        max_merged_seq_length=args.max_length,
        modality_start_end_token_indices={"crystal": (
            tokenizer.convert_tokens_to_ids("<crystal_start>"),
            tokenizer.convert_tokens_to_ids("<crystal_end>"),
        )},
        projector_norm_mode="l2_token",
    )
    llm = UnifiedTransformer(config).to("xpu").train()
    atom_ids = [tokenizer.convert_tokens_to_ids(f"[atoms_{i}]") for i in range(8)]
    read = build_readout(
        {"positions": "token_ids", "token_ids": atom_ids, "context_tokens": 128}, d_model=2048,
    )

    def readout_for(inputs):
        condition, _, _, _ = llm._output_condition(inputs)
        features = BackboneFeatures(
            condition.hidden_states, condition.attention_mask, token_ids=condition.token_ids,
        )
        return condition, read(features)

    condition, readout = readout_for(batch)
    if readout.tokens.shape != (len(examples), 136, 2048):
        raise RuntimeError(f"Unexpected readout shape {tuple(readout.tokens.shape)}")
    if len(examples) > 1:
        with torch.no_grad():
            for row, example in enumerate(examples):
                _, alone = readout_for(to_xpu([example])[0])
                if not torch.equal(readout.source_positions[row], alone.source_positions[0]):
                    raise RuntimeError(f"Row {row} readout positions depend on batching")
                # Batched and single bf16 backbones differ by rounding, so bound
                # each token's relative error rather than every element.
                batched, single = readout.tokens[row].float(), alone.tokens[0].float()
                error = ((batched - single).norm(dim=-1) / single.norm(dim=-1)).max().item()
                if error > 0.1:
                    raise RuntimeError(f"Row {row} batched readout relative error {error:.3g} exceeds 0.1")

    csp, bridge, _, _ = build_csp_model(
        args.csp_dir, args.csp_sha256, full=True, ipa_mode="C", ipa_scale=0.1,
        random_bridge=True, device="xpu",
    )
    graphs = [
        set_chemical_system_string(symmetrize_lattice(ChemGraph(
            pos=target["frac"], cell=target["cell"].unsqueeze(0),
            atomic_numbers=target["atomic_numbers"],
            num_atoms=torch.tensor([len(target["atomic_numbers"])]),
        )))
        for target in targets
    ]
    chem = collate(graphs).to("xpu")
    chem["alm_embedding"] = readout.tokens.float()
    loss, _ = csp.calc_loss(chem)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite diffusion loss: {loss}")
    loss.backward()

    def grad_max(params):
        grads = [p.grad for p in params if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            return None
        return max(g.abs().max().item() for g in grads)

    has_input = any(example["crystal"].numel() for example in examples)
    projector = grad_max(llm.projectors["crystal"].parameters()) if has_input else 0.0
    bridge_grad = grad_max(bridge.parameters())
    if any(p.grad is not None for p in llm.backbone.parameters()):
        raise RuntimeError("Frozen backbone received gradients")
    if has_input and not projector:
        raise RuntimeError("No finite nonzero crystal-projector gradient")
    if not bridge_grad:
        raise RuntimeError("No finite nonzero bridge gradient")
    print(
        f"atoms_in={[len(e['crystal']) for e in examples]} "
        f"atoms_out={[len(t['atomic_numbers']) for t in targets]} "
        f"merged={condition.attention_mask.sum(dim=1).tolist()} readout={tuple(readout.tokens.shape)} "
        f"loss={loss.item():.6g} projector_grad_max={projector:.3g} bridge_grad_max={bridge_grad:.3g} "
        f"peak_mem_gb={torch.xpu.max_memory_allocated() / 2**30:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
