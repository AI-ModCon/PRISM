"""Per-layer weight drift of fine-tuned checkpoints from a reference (CPU only, no model forward).

    python applications/bioreason/helpers/weight_drift.py --ref base --out drift.json --png drift.png \
        m0=<ckpt> b1=<ckpt> b2=<ckpt>
    python applications/bioreason/helpers/weight_drift.py --ref <M0 ckpt> b1=<ckpt>      # movement of Stage B from M0

For every backbone tensor, relative drift = ||theta - theta_ref||_2 / ||theta_ref||_2 (float32). Tensors are aggregated per
transformer layer (attention, MLP, norms) and for the embeddings / output head. ``--ref base`` reads the pristine
allenai/Olmo-3-7B-Think safetensors from the Hugging Face cache; otherwise a checkpoint dir. Only the backbone is compared
(keys ``backbone.*``); embeddings are compared on the rows both files share (the BioReason tokenizer adds modality
tokens). Checkpoints are bf16, so updates smaller than bf16 resolution do not appear: a drift of exactly 0 means unchanged
at bf16 precision, not that no gradient flowed.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

from safetensors import safe_open

HF = os.environ.get("HF_HOME", "/flare/ModCon/abalaji/cache/model_weights")


def _files(spec: str) -> list[str]:
    if spec == "base":
        return sorted(glob.glob(os.path.join(HF, "hub", "models--allenai--Olmo-3-7B-Think", "snapshots", "*", "*.safetensors")))
    return [os.path.join(spec, "model.safetensors")]


def backbone_index(spec: str) -> dict[str, str]:
    """backbone tensor name (``model.layers.3...``) -> file."""
    idx = {}
    for f in _files(spec):
        with safe_open(f, "pt") as s:
            for k in s.keys():  # noqa: SIM118 (safe_open is not a mapping)
                name = k[len("backbone."):] if k.startswith("backbone.") else k
                if name.startswith(("model.", "lm_head")):
                    idx[name] = f
    return idx


def group(name: str) -> str:
    m = re.match(r"model\.layers\.(\d+)\.(self_attn|mlp)\.", name)
    if m:
        return f"layer{int(m.group(1)):02d}.{m.group(2)}"
    m = re.match(r"model\.layers\.(\d+)\.", name)
    if m:
        return f"layer{int(m.group(1)):02d}.norm"
    return {"model.embed_tokens.weight": "embed", "lm_head.weight": "lm_head"}.get(name, "other")


def drift(ref: dict[str, str], cur: dict[str, str]) -> dict[str, dict]:
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    for name, f_cur in cur.items():
        if name not in ref:
            continue
        with safe_open(ref[name], "pt") as a, safe_open(f_cur, "pt") as b:
            for pre in ("backbone.", ""):
                try:
                    x, y = a.get_tensor(name).float(), b.get_tensor(pre + name).float()
                    break
                except Exception:  # noqa: BLE001
                    continue
            else:
                continue
        if x.shape != y.shape:  # resized embedding / head: compare the shared rows
            n = min(x.shape[0], y.shape[0])
            x, y = x[:n], y[:n]
        g = group(name)
        num[g] = num.get(g, 0.0) + float(((y - x) ** 2).sum())
        den[g] = den.get(g, 0.0) + float((x**2).sum())
    return {g: {"rel_l2": (num[g] ** 0.5) / max(den[g] ** 0.5, 1e-12), "delta_l2": num[g] ** 0.5} for g in num}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="base", help="'base' or a checkpoint dir")
    ap.add_argument("--out", default="")
    ap.add_argument("--png", default="")
    ap.add_argument("models", nargs="+", help="label=checkpoint dir")
    a = ap.parse_args()
    ref = backbone_index(a.ref)
    results = {}
    for pair in a.models:
        label, path = pair.split("=", 1)
        results[label] = drift(ref, backbone_index(path))
        if not results[label]:
            print(f"{label}: no backbone tensors in this checkpoint (LoRA runs keep the backbone frozen and save the "
                  f"adapter separately in lora_adapter.pt); skipped", flush=True)
            continue
        tot_n = sum(v["delta_l2"] ** 2 for v in results[label].values()) ** 0.5
        layers = [v["rel_l2"] for g, v in results[label].items() if g.startswith("layer")]
        print(f"{label}: ||delta|| = {tot_n:.4f}; per-layer relative drift min/mean/max = "
              f"{min(layers):.2e} / {sum(layers) / len(layers):.2e} / {max(layers):.2e}; "
              f"embed {results[label].get('embed', {}).get('rel_l2', float('nan')):.2e}; "
              f"lm_head {results[label].get('lm_head', {}).get('rel_l2', float('nan')):.2e}", flush=True)
    if a.out:
        json.dump({"ref": a.ref, "models": results}, open(a.out, "w"), indent=1)
    if a.png:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
        for k, kind in enumerate(("self_attn", "mlp")):
            for label, res in results.items():
                xs = sorted(int(g[5:7]) for g in res if g.startswith("layer") and g.endswith(kind))
                ax[k].plot(xs, [res[f"layer{i:02d}.{kind}"]["rel_l2"] for i in xs], lw=1.6, label=label)
            ax[k].set_title(kind.replace("_", "-"), fontsize=10)
            ax[k].set_xlabel("layer")
            ax[k].grid(alpha=0.25)
        ax[0].set_ylabel(f"relative drift from {os.path.basename(a.ref.rstrip('/')) if a.ref != 'base' else 'base'}")
        ax[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(a.png, dpi=200)


if __name__ == "__main__":
    main()
