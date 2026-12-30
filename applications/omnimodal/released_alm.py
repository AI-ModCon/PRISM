"""Inference adapters for released ALM checkpoints; scoring remains in PRISM."""

from __future__ import annotations

import io
from collections import Counter

import torch
from ase.data import chemical_symbols
from ase.io import write
from omegaconf import OmegaConf


class _LegacyChatTokenizer:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def apply_chat_template(self, *args, **kwargs):
        kwargs.setdefault("return_dict", False)
        return self._tokenizer.apply_chat_template(*args, **kwargs)


class ReleasedCore:
    def __init__(self, checkpoint, device):
        from loader import load_alm

        self.device = device
        self.model, self.tokenizer = load_alm(
            checkpoint=checkpoint, device=device, use_cached_embeddings=True,
            attn_implementation="sdpa",
        )

    def predict_property(self, property_name, crystal, max_new_tokens):
        from utils import _property_task

        task = _property_task(property_name)
        ids = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": task["system"]},
             {"role": "user", "content": task["user"]}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        crystal = crystal[:1792]
        if len(ids) - 1 + len(crystal) + max_new_tokens > 2048:
            return None
        ids = torch.tensor(ids, device=self.device)
        mask = torch.ones_like(ids)
        with torch.no_grad():
            text = self.model.llm.get_input_embeddings()(ids)
            features, counts = self.model.encode_cached_atoms([crystal])
            embeddings, _, attention, _ = self.model._merge_embeddings(
                [text], list(features.split(counts)), [ids], [torch.full_like(ids, -100)], [mask]
            )
            stops = list(dict.fromkeys(
                token for token in (
                    self.tokenizer.convert_tokens_to_ids("<|im_end|>"), self.tokenizer.eos_token_id
                ) if token is not None
            ))
            generated = self.model.llm.generate(
                inputs_embeds=embeddings, attention_mask=attention, max_new_tokens=max_new_tokens,
                do_sample=False, eos_token_id=stops, pad_token_id=self.tokenizer.pad_token_id,
            )[0].tolist()
        stop_at = next((i for i, token in enumerate(generated) if token in stops), None)
        continuation = generated if stop_at is None else generated[:stop_at]
        return {
            "output": self.tokenizer.decode(continuation, skip_special_tokens=True),
            "generated_tokens": len(generated),
            "stop_token": generated[stop_at] if stop_at is not None else None,
            "token_limit_reached": stop_at is None and len(generated) >= max_new_tokens,
        }


class ReleasedEdit:
    def __init__(self, checkpoint, device, diffusion_steps, guidance_scale):
        from eval_bridge_csp import build_csp_sampler
        from generate_stage3 import (
            _alm_kwargs_from_ckpt,
            _load_bridge_ckpt,
            _mid_dim_from_ckpt,
            build_pl_module,
        )
        from loader import load_alm

        bridge_path = checkpoint / "atoms_mapper.pt"
        bridge = _load_bridge_ckpt(bridge_path)
        self.device = device
        self.model, self.tokenizer = load_alm(
            checkpoint=checkpoint, device=device, use_cached_embeddings=True,
            attn_implementation="sdpa", **_alm_kwargs_from_ckpt(bridge),
        )
        self.diffusion = build_pl_module(
            bridge_path, "mattergen_base", hidden_dim=self.model.llm_hidden_dim,
            K=len(self.model.output_atom_token_ids), mid_dim=_mid_dim_from_ckpt(bridge),
            device=device, model_path=str(checkpoint / "csp_backbone"), ckpt=bridge,
        )
        self.sampler = build_csp_sampler(self.diffusion, guidance_scale, diffusion_steps)

    def generate_edit(self, record, crystal, numbers, num_samples):
        from eval_bridge_csp import build_csp_condition_loader
        from generate_stage3 import get_alm_embedding
        from mattergen.generator import draw_samples_from_sampler
        from pymatgen.io.ase import AseAtomsAdaptor

        counts = dict(Counter(chemical_symbols[number] for number in numbers))
        with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=False):
            embedding = get_alm_embedding(
                self.model, _LegacyChatTokenizer(self.tokenizer), record["user_prompt"], self.device,
                atom_embed=crystal, wrap_user_template=False, json_counts=counts,
            )
            loader = build_csp_condition_loader(counts, num_samples, embedding)
            structures = draw_samples_from_sampler(
                sampler=self.sampler, condition_loader=loader, properties_to_condition_on=None,
                output_path=None, cfg=OmegaConf.create({}), record_trajectories=False,
            )
        if len(structures) != num_samples:
            raise ValueError(f"Released Edit returned {len(structures)} candidates, expected {num_samples}")
        outputs = []
        for structure in structures:
            buffer = io.BytesIO()
            write(buffer, AseAtomsAdaptor.get_atoms(structure), format="cif")
            outputs.append(buffer.getvalue().decode("utf-8"))
        return outputs
