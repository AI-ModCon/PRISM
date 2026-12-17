#!/usr/bin/env python3
"""Extract the text language model from a Nemotron 3 Omni checkpoint.

`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` bundles a NemotronH
hybrid Mamba-2 / MoE / attention LM with a RADIO vision tower and a Parakeet
audio encoder, behind one remote-code class that `AutoModelForCausalLM` cannot
use as a plain LM. PRISM supplies its own modality encoders and only needs the
LM, so this writes a standalone `NemotronHForCausalLM` checkpoint that PRISM
loads like any other backbone (`model.backbone_id: <output-dir>`):

    <output-dir>/
      config.json                   the source `llm_config`, plus an auto_map
                                    pointing at the bundled remote code
      configuration_nemotron_h.py   copied from the source repository
      modeling_nemotron_h.py        copied, with a transformers-5.2 import shim and
                                    supports_gradient_checkpointing = True
      tokenizer*.json, special_tokens_map.json, chat_template.jinja,
      generation_config.json
      model-0000N-of-0000M.safetensors, model.safetensors.index.json
                                    `language_model.*` tensors only, prefix
                                    stripped (`backbone.*`, `lm_head.*`)

Only the shards that hold `language_model.*` tensors are downloaded. On
Kestrel, run it on a login node (compute nodes have no outbound network), for
example inside the PRISM image:

    prism_exec python3 tools/extract_nemotron_omni_text.py \\
        --output-dir "$HF_HOME/nemotron-3-nano-omni-30b-a3b-text"

Before it exits it checks the result: it builds the model on the meta device
from the written config and code, and requires its parameter names and shapes
to match the extracted tensors exactly.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_REPO_ID = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
LM_PREFIX = "language_model."
CODE_FILES = ("configuration_nemotron_h.py", "modeling_nemotron_h.py")
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
)
AUTO_MAP = {
    "AutoConfig": "configuration_nemotron_h.NemotronHConfig",
    "AutoModel": "modeling_nemotron_h.NemotronHModel",
    "AutoModelForCausalLM": "modeling_nemotron_h.NemotronHForCausalLM",
}

# The remote code imports `resolve_internal_import`, which first appeared after
# transformers 5.2.0. 5.2.0 is pinned for the Intern-S2 encoder. The fallback
# copies the upstream lookup exactly (transformers 5.27.1), including the
# top-level check first: a plain dotted walk fails on mamba_ssm, whose
# `ops.triton.selective_state_update` is re-exported as a function and shadows
# the submodule.
_SHIM_OLD = "from transformers.utils.import_utils import resolve_internal_import\n"
_SHIM_NEW = '''try:
    from transformers.utils.import_utils import resolve_internal_import
except ImportError:  # transformers < 5.3 (PRISM pins 5.2.0 for Intern-S2)
    def resolve_internal_import(module, chained_path):
        """Same lookup as transformers >= 5.3: the last name at the top level
        first (kernels-community builds re-export it there), then the full
        dotted path."""
        if not module:
            return None
        if final := getattr(module, chained_path.split(".")[-1], None):
            return final
        final = module
        for name in chained_path.split("."):
            final = getattr(final, name, None)
            if not final:
                return None
        return final
'''

# PRISM enables gradient checkpointing on every backbone (src/train.py), which
# transformers refuses unless the model class opts in. Upstream's native
# nemotron_h sets the flag (transformers 5.27.1). The remote copy omits it,
# although NemotronHBlock is a GradientCheckpointingLayer.
_GC_ANCHOR = """    base_model_prefix = "backbone"
    _no_split_modules = ["NemotronHBlock"]
"""
_GC_PATCHED = """    base_model_prefix = "backbone"
    # Added by PRISM's extract_nemotron_omni_text.py. Upstream transformers'
    # native nemotron_h sets this (5.27.1); the remote copy omits it although
    # NemotronHBlock is a GradientCheckpointingLayer.
    supports_gradient_checkpointing = True
    _no_split_modules = ["NemotronHBlock"]
"""

# The fused training path (mamba_split_conv1d_scan_combined) calls
# `causal_conv1d_cuda.causal_conv1d_fwd/bwd`: the compiled extension of the
# original causal-conv1d package. The kernels-community causal-conv1d build
# exposes ops through cpp_functions instead, so mamba-ssm's import of
# causal_conv1d_cuda fails and the fused path asserts in train mode
# ("causal_conv1d_cuda is not available"). The unfused kernel path
# (causal_conv1d_fn + Triton mamba_chunk_scan_combined) works with those builds
# and is the one validated for PRISM. So the mixer reads use_mem_eff_path from
# the config (upstream hardcodes True), and the extracted config sets it False.
_MEM_EFF_REASON = "kernels-community causal-conv1d has no causal_conv1d_cuda for the fused path"
_MEM_EFF_OLD = "        self.use_mem_eff_path = True\n"
_MEM_EFF_NEW = (
    "        # PRISM: configurable (upstream hardcodes True). See _MEM_EFF_REASON in\n"
    "        # tools/extract_nemotron_omni_text.py for why the extracted config sets False.\n"
    "        self.use_mem_eff_path = getattr(config, \"use_mem_eff_path\", True)\n"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--max-shard-gb",
        type=float,
        default=5.0,
        help="Approximate size of each output safetensors shard (default: 5).",
    )
    parser.add_argument(
        "--delete-source-shards",
        action="store_true",
        help="Remove the downloaded source shards from the HF cache after a "
        "successful extraction (the source checkpoint is ~66 GB).",
    )
    return parser.parse_args()


def _write_code(src: Path, out: Path) -> None:
    for name in CODE_FILES:
        text = (src / name).read_text(encoding="utf-8")
        if name == "modeling_nemotron_h.py":
            if _SHIM_OLD not in text:
                raise SystemExit(f"{name}: expected import of resolve_internal_import not found")
            text = text.replace(_SHIM_OLD, _SHIM_NEW, 1)
            if _GC_ANCHOR not in text:
                raise SystemExit(f"{name}: NemotronHPreTrainedModel anchor not found")
            text = text.replace(_GC_ANCHOR, _GC_PATCHED, 1)
            if text.count(_MEM_EFF_OLD) != 1:
                raise SystemExit(f"{name}: use_mem_eff_path assignment not found")
            text = text.replace(_MEM_EFF_OLD, _MEM_EFF_NEW, 1)
        (out / name).write_text(text, encoding="utf-8")
    for name in TOKENIZER_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, out / name)


def _write_config(src: Path, out: Path) -> dict:
    source = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg = dict(source["llm_config"])
    cfg["architectures"] = ["NemotronHForCausalLM"]
    cfg["auto_map"] = AUTO_MAP
    cfg["use_mem_eff_path"] = False  # see _MEM_EFF_REASON
    cfg.setdefault("torch_dtype", source.get("torch_dtype", "bfloat16"))
    cfg["_prism_source"] = {"repo_id": source.get("_name_or_path"), "component": "llm_config"}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return cfg


def _extract_weights(src: Path, out: Path, weight_map: dict[str, str], max_bytes: int) -> dict[str, tuple]:
    from safetensors import safe_open
    from safetensors.torch import save_file

    by_shard: dict[str, list[str]] = defaultdict(list)
    for key, shard in weight_map.items():
        if key.startswith(LM_PREFIX):
            by_shard[shard].append(key)

    shapes: dict[str, tuple] = {}
    pending: dict = {}
    pending_bytes = 0
    written: list[tuple[str, list[str]]] = []

    def flush() -> None:
        nonlocal pending, pending_bytes
        if not pending:
            return
        name = f"part-{len(written):05d}.safetensors"
        save_file(pending, str(out / name), metadata={"format": "pt"})
        written.append((name, list(pending)))
        print(f"  wrote {name}: {len(pending)} tensors, {pending_bytes / 1e9:.2f} GB", flush=True)
        pending, pending_bytes = {}, 0

    for shard in sorted(by_shard):
        with safe_open(str(src / shard), framework="pt") as fh:
            for key in sorted(by_shard[shard]):
                tensor = fh.get_tensor(key)
                new_key = key[len(LM_PREFIX):]
                pending[new_key] = tensor
                shapes[new_key] = tuple(tensor.shape)
                pending_bytes += tensor.numel() * tensor.element_size()
                if pending_bytes >= max_bytes:
                    flush()
    flush()

    # Rename to the standard HF sharded layout and write the index.
    total = len(written)
    index = {"metadata": {"total_size": 0}, "weight_map": {}}
    for i, (tmp, keys) in enumerate(written, start=1):
        final = f"model-{i:05d}-of-{total:05d}.safetensors"
        (out / tmp).rename(out / final)
        index["metadata"]["total_size"] += (out / final).stat().st_size
        for key in keys:
            index["weight_map"][key] = final
    (out / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return shapes


def _verify(out: Path, shapes: dict[str, tuple]) -> int:
    """Build the model on the meta device and require an exact key/shape match."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(out), trust_remote_code=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    missing = sorted(set(expected) - set(shapes))
    unexpected = sorted(set(shapes) - set(expected))
    mismatched = sorted(k for k in set(expected) & set(shapes) if expected[k] != shapes[k])
    if missing or unexpected or mismatched:
        print("VERIFY FAILED", file=sys.stderr)
        print(f"  missing ({len(missing)}): {missing[:10]}", file=sys.stderr)
        print(f"  unexpected ({len(unexpected)}): {unexpected[:10]}", file=sys.stderr)
        print(f"  shape mismatch ({len(mismatched)}): {mismatched[:10]}", file=sys.stderr)
        raise SystemExit(1)
    n_params = sum(torch.Size(s).numel() for s in shapes.values())
    print(f"verified: {len(shapes)} tensors, {n_params / 1e9:.2f} B parameters, "
          f"class {type(model).__name__}, hidden_size {config.hidden_size}")
    return n_params


def main() -> None:
    args = _parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download

    index_path = Path(hf_hub_download(args.repo_id, "model.safetensors.index.json", revision=args.revision))
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    lm_shards = sorted({s for k, s in weight_map.items() if k.startswith(LM_PREFIX)})
    print(f"{args.repo_id}: {len(lm_shards)} of {len(set(weight_map.values()))} shards hold {LM_PREFIX}* tensors")

    src = Path(
        snapshot_download(
            args.repo_id,
            revision=args.revision,
            allow_patterns=["config.json", *CODE_FILES, *TOKENIZER_FILES, *lm_shards],
        )
    )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.safetensors"):
        stale.unlink()
    _write_code(src, out)
    cfg = _write_config(src, out)
    print(f"text config: model_type={cfg.get('model_type')} hidden_size={cfg.get('hidden_size')} "
          f"layers={cfg.get('num_hidden_layers')} pattern={cfg.get('hybrid_override_pattern')}")
    shapes = _extract_weights(src, out, weight_map, int(args.max_shard_gb * 1e9))
    _verify(out, shapes)

    if args.delete_source_shards:
        for shard in lm_shards:
            link = src / shard
            blob = link.resolve()
            link.unlink(missing_ok=True)
            blob.unlink(missing_ok=True)
        print(f"deleted {len(lm_shards)} source shards from the HF cache")
    print(f"Extracted text LM to {out.resolve()}")


if __name__ == "__main__":
    main()
