#!/usr/bin/env python3
"""Save a NemotronH checkpoint in transformers-native format (transformers >= 5.3).

The text LM written by tools/extract_nemotron_omni_text.py uses the remote-code
layout: `backbone.*` keys and one module per expert. transformers' native
`nemotron_h` loads it through a conversion mapping (rename to `model.*`, stack
the 128 experts per MoE layer) that runs on every load. That took 5-16 minutes
per rank and tripped PRISM's 10-minute distributed barrier. Saving once in
native format makes later loads a plain read.

    python3 tools/save_native_nemotron_h.py \\
        --src "$HF_HOME/nemotron-3-nano-omni-30b-a3b-text" \\
        --out "$HF_HOME/nemotron-3-nano-omni-30b-a3b-text-native"

It loads --src through the native class (ignoring its auto_map), writes --out
with save_pretrained plus the tokenizer files, then reloads --out and requires
every tensor to be identical. Needs host RAM for about two copies of the model
(~120 GB for Nemotron 3 Omni); a GPU is not needed.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import tempfile
import time
from pathlib import Path

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "chat_template.jinja", "generation_config.json")
REMOTE_ONLY_KEYS = ("auto_map", "_prism_source", "use_mem_eff_path")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", required=True, type=Path, help="Extracted remote-layout NemotronH dir")
    p.add_argument("--out", required=True, type=Path, help="Output dir (native layout)")
    p.add_argument("--max-shard-size", default="5GB")
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM

    def load(path: Path):
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            str(path), dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
        )
        print(f"loaded {type(model).__module__}.{type(model).__name__} from {path} "
              f"in {time.perf_counter() - t0:.0f}s", flush=True)
        return model

    # A view of --src whose config has no auto_map, so the native class is used.
    with tempfile.TemporaryDirectory(dir=args.out.parent) as view:
        view = Path(view)
        for f in args.src.iterdir():
            if f.name != "config.json" and not f.name.endswith(".py"):
                (view / f.name).symlink_to(f.resolve())
        cfg = json.loads((args.src / "config.json").read_text())
        for key in REMOTE_ONLY_KEYS:
            cfg.pop(key, None)
        cfg["architectures"] = ["NemotronHForCausalLM"]
        (view / "config.json").write_text(json.dumps(cfg, indent=2))

        model = load(view)
        if "nemotron_h" not in type(model).__module__ or "transformers_modules" in type(model).__module__:
            raise SystemExit(f"expected transformers' native nemotron_h, got {type(model).__module__}")
        tmp = args.out.with_name(args.out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(str(tmp), max_shard_size=args.max_shard_size)
        for name in TOKENIZER_FILES:
            if (args.src / name).exists():
                shutil.copy2(args.src / name, tmp / name)
        reference = model.state_dict()

    reloaded = load(tmp).state_dict()
    if set(reloaded) != set(reference):
        raise SystemExit(f"key mismatch after reload: {sorted(set(reloaded) ^ set(reference))[:5]}")
    bad = [k for k in reloaded if not torch.equal(reloaded[k], reference[k])]
    if bad:
        raise SystemExit(f"tensors differ after reload: {bad[:5]}")
    print(f"reload identical: {len(reloaded)} tensors", flush=True)
    del model, reference, reloaded
    gc.collect()

    if args.out.exists():
        shutil.rmtree(args.out)
    tmp.rename(args.out)
    print(f"native checkpoint written to {args.out}")


if __name__ == "__main__":
    main()
