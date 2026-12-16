"""Download the ALM (Edamadaka et al., 2026) understanding and generation datasets.

Understanding (5 Stage-2 buckets: describe, property_apps, arxiv, camel, mascqa):
  GPT-Narratives, JARVIS arXiv, CAMEL-AI chemistry/physics, MaScQA.
  LLM4Mat-Bench is Google Drive only; pass --llm4mat to fetch it with `gdown`.
Generation (7 buckets): LearningMatter/ALM-Bench (alm_bench/* and pretraining/*).

The layout matches the ALM repo's ``$ALM_DATA_ROOT`` expectations.
"""

import argparse
import subprocess
import zipfile
from pathlib import Path

HF = "https://huggingface.co/datasets"
ALM_BENCH_FILES = [
    *(f"alm_bench/{b}.parquet" for b in ("atomtxt", "app", "ood", "polymorph", "doping")),
    *(f"alm_bench/eval/{b}.parquet" for b in ("atomtxt", "app", "ood", "polymorph", "doping")),
    "pretraining/describe.parquet",
    "pretraining/csp.parquet",
]
NARRATIVES = ["aflow2", "dft_3d", "mp_3d_2020", "oqmd"]
MASCQA_RAW = "https://raw.githubusercontent.com/M3RG-IITD/MaScQA/main"
JARVIS_ARXIV = "https://ndownloader.figshare.com/files/26804795"
LLM4MAT_DRIVE = "https://drive.google.com/drive/folders/12n3H9BU3AoQn7ikeR7PUrmmPRZ4LyvdX"


def fetch(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    # -C - resumes partial files; curl exits non-zero on HTTP errors.
    subprocess.run(["curl", "-sfL", "-C", "-", "-o", str(dst), url], check=True)


def unzip(zip_path: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dst)


def download_generation(root: Path) -> None:
    for rel in ALM_BENCH_FILES:
        fetch(f"{HF}/LearningMatter/ALM-Bench/resolve/main/{rel}", root / "ALM-Bench" / rel)


def download_understanding(root: Path) -> None:
    for name in NARRATIVES:
        fn = f"{name}_gpt_narratives.parquet"
        fetch(
            f"{HF}/yjeong/GPT-Narratives-for-Materials/resolve/main/{fn}",
            root / "GPT-Narratives-for-Materials" / fn,
        )
    for sub in ("chemistry", "physics"):
        zip_path = root / "camel-ai" / f"{sub}.zip"
        fetch(f"{HF}/camel-ai/{sub}/resolve/main/{sub}.zip", zip_path)
        # Separate subdirs: chemistry and physics reuse the same file names.
        unzip(zip_path, root / "camel-ai" / sub)
    fetch(f"{MASCQA_RAW}/mascqa-eval.json", root / "MaScQA" / "mascqa-eval.json")
    fetch(
        f"{MASCQA_RAW}/scoresheets/all_questions.xlsx",
        root / "MaScQA" / "scoresheets" / "all_questions.xlsx",
    )
    arxiv_zip = root / "jarvis" / "arXivdataset.json.zip"
    fetch(JARVIS_ARXIV, arxiv_zip)
    unzip(arxiv_zip, root / "jarvis")


def download_llm4mat(root: Path) -> None:
    out = root / "LLM4Mat-Bench"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gdown", "--folder", LLM4MAT_DRIVE], cwd=out, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="Data root (ALM_DATA_ROOT)")
    p.add_argument("--only", choices=["understanding", "generation"], default=None)
    p.add_argument("--llm4mat", action="store_true", help="Also fetch LLM4Mat-Bench (needs gdown)")
    args = p.parse_args()

    if args.only in (None, "generation"):
        download_generation(args.root)
    if args.only in (None, "understanding"):
        download_understanding(args.root)
        if args.llm4mat:
            download_llm4mat(args.root)


if __name__ == "__main__":
    main()
