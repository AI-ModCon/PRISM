#!/usr/bin/env python3
"""Validate one cached LLM4Mat record against a local OLMo backbone on XPU."""

import argparse

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.config import ModelConfig
from src.data.alm_cached_shard import iter_cached_shard
from src.data.alm_tasks import format_alm_describe, format_alm_property
from src.data.collate import MultimodalCollator
from src.model import UnifiedTransformer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="LLM4Mat source tar")
    parser.add_argument("--cache", required=True, help="Completed OrbV3 cache directory")
    parser.add_argument("--orb-sha256", required=True, help="Expected Orb checkpoint SHA-256")
    parser.add_argument("--backbone", required=True, help="Local OLMo checkpoint snapshot")
    parser.add_argument("--property", required=True, help="Numeric property in the first record")
    parser.add_argument("--tokenizer", default="tokenizers/prism-olmo-1b-omnimodal")
    parser.add_argument("--max-crystal-atoms", type=int, default=1792)
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args()

    if not torch.xpu.is_available():
        raise RuntimeError("The ALM OLMo smoke requires an available XPU")

    first = None
    for row in iter_cached_shard(
        args.source, args.cache, structure_field="cif_structure",
        checkpoint_sha256=args.orb_sha256,
    ):
        if first is None:
            first = row
    if first is None:
        raise ValueError("The source/cache shard pair is empty")
    key, source, features = first
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    start = tokenizer.convert_tokens_to_ids("<crystal_start>")
    end = tokenizer.convert_tokens_to_ids("<crystal_end>")
    kwargs = dict(max_crystal_atoms=args.max_crystal_atoms, max_merged_length=args.max_length)
    examples = {
        "describe": format_alm_describe(source["record"], features, tokenizer, **kwargs),
        "property": format_alm_property(source["record"], args.property, features, tokenizer, **kwargs),
    }

    config = ModelConfig(
        modalities=["text", "crystal"],
        is_interleaved_qa=True,
        llm_backbone_id=args.backbone,
        llm_tokenizer_id=args.tokenizer,
        freeze_backbone=True,
        max_crystal_atoms=args.max_crystal_atoms,
        max_merged_seq_length=args.max_length,
        modality_start_end_token_indices={"crystal": (start, end)},
        projector_norm_mode="l2_token",
    )
    model = UnifiedTransformer(config).to("xpu").train()
    collate = MultimodalCollator(tokenizer)
    for name, example in examples.items():
        batch = collate([example])
        batch = {
            key: [item.to("xpu").requires_grad_() for item in value]
            if key == "crystal" else value.to("xpu")
            for key, value in batch.items()
        }
        marker_pos = (example["text"] == start).nonzero(as_tuple=True)[0]
        if len(marker_pos) != 1 or example["text"][marker_pos.item() + 1] != end:
            raise RuntimeError("Expected one adjacent crystal marker pair")
        marker_pos = marker_pos.item()
        expected = torch.cat([
            example["text_labels"][:marker_pos],
            torch.full((min(len(features), args.max_crystal_atoms),), -100, dtype=torch.long),
            example["text_labels"][marker_pos + 2:],
        ])
        embeddings = model._process_multimodal_embeddings(batch)
        _, mask, _, labels = model._forward_interleave_qa(
            batch, embeddings, model._modality_pad_masks,
        )
        if int(mask.sum()) != len(expected) or not torch.equal(labels[0].cpu(), expected):
            raise RuntimeError("Merged labels or crystal mask do not match the formatted example")
        del embeddings, mask

        model.zero_grad(set_to_none=True)
        logits, loss = model(batch)
        reference = F.cross_entropy(logits[0, :-1].float(), expected[1:].to("xpu"), ignore_index=-100)
        torch.testing.assert_close(loss.float(), reference, rtol=2e-2, atol=2e-2)
        if not torch.isfinite(loss) or loss.item() <= 0:
            raise RuntimeError(f"Invalid {name} loss: {loss}")
        loss.backward()
        grad = model.projectors["crystal"].fc1.weight.grad
        if grad is None or not torch.isfinite(grad).all() or not grad.abs().any():
            raise RuntimeError(f"No finite nonzero crystal-projector gradient for {name}")
        if batch["crystal"][0].grad is not None or any(p.grad is not None for p in model.backbone.parameters()):
            raise RuntimeError("Cached Orb features and frozen backbone must not receive gradients")
        print(
            f"{name}: key={key} atoms={len(features)} merged={len(expected)} "
            f"supervised={int(expected.ne(-100).sum())} loss={loss.item():.6g} "
            f"projector_grad_max={grad.abs().max().item():.6g}",
            flush=True,
        )


if __name__ == "__main__":
    main()
