"""Overlay one model.safetensors on another and write the union as a new checkpoint.

DeepSpeed checkpoints hold only the tensors a stage trained (plus projectors and the GO encoder). The
BioReason-Pro stages build on each other, so a stage needs the backbone and DNA projector from the DNA
baseline (M0) together with the protein/GO tensors from alignment: ``--base`` is M0, ``--overlay`` is the
alignment checkpoint, and overlay tensors win on a name clash.

  python merge_checkpoints.py --base <m0>/step_final --overlay <align>/step_final --out <dir>

The output dir gets model.safetensors and the overlay's training_state.json (read by the weights-only
loader). Vocabulary-size tensors are not touched here: the loader pads them to the current tokenizer.
"""

import argparse
import json
import os
import shutil

from safetensors import safe_open
from safetensors.torch import save_file


def load(path: str) -> dict:
    with safe_open(os.path.join(path, "model.safetensors"), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base, overlay = load(args.base), load(args.overlay)
    clash = sorted(set(base) & set(overlay))
    merged = {**base, **overlay}
    os.makedirs(args.out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in merged.items()}, os.path.join(args.out, "model.safetensors"))
    state = os.path.join(args.overlay, "training_state.json")
    if os.path.exists(state):
        shutil.copy(state, os.path.join(args.out, "training_state.json"))
    print(json.dumps({"base": len(base), "overlay": len(overlay), "overridden_by_overlay": len(clash),
                      "merged": len(merged), "out": args.out}))


if __name__ == "__main__":
    main()
