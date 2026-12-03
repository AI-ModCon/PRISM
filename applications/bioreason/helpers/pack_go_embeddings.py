"""Pack BioReason-Pro's per-term GO embeddings into one file for GOGraphEncoder.

BioReason-Pro ships ``go_embeddings/GO_xxxxxxx.safetensors`` (one 2560-d vector per term, ~43k files).
Reading that directory on every rank is slow on Lustre, so this writes a single ``go_embeddings.pt``
(``{"terms": [...], "embeddings": (N, 2560) bf16}``) that ``src.encoders.go_graph.load_go_embeddings`` reads.

  python applications/bioreason/helpers/pack_go_embeddings.py --src <dir of GO_*.safetensors> --out go_embeddings.pt
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors import safe_open


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    files = sorted(f for f in os.listdir(args.src) if f.startswith("GO_") and f.endswith(".safetensors"))
    def load(f: str) -> torch.Tensor:
        with safe_open(os.path.join(args.src, f), framework="pt") as h:
            return h.get_tensor(next(iter(h.keys()))).to(torch.bfloat16)

    # Many small files on Lustre: reading them concurrently hides the per-file latency.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for i, row in enumerate(pool.map(load, files)):
            rows.append(row)
            if (i + 1) % 5000 == 0:
                print(f"  read {i + 1}/{len(files)}", flush=True)
    terms = [f.removesuffix(".safetensors").replace("GO_", "GO:", 1) for f in files]
    emb = torch.stack(rows)
    tmp = args.out + ".tmp"
    torch.save({"terms": terms, "embeddings": emb}, tmp)
    os.replace(tmp, args.out)  # atomic: a half-written file is never visible under the final name
    print(f"packed {len(terms)} terms, shape {tuple(emb.shape)} -> {args.out}")


if __name__ == "__main__":
    main()
