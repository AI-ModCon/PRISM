# 1. Environment

Training uses OLMo-1B, PRISM's Intern-S2 Preview 397B time-series encoder,
and a newly initialized linear quantile head. The 397B label identifies the
source model; PRISM extracts only its time-series encoder weights.

## Clone the repository

PRISM vendors the Walrus encoder as a git submodule, and the Aurora environment
build fails if it is missing, so clone recursively:

```bash
git clone --recursive https://github.com/AI-ModCon/PRISM.git
cd PRISM
git checkout scits-demo
git submodule update --init --recursive
```

## Build the Aurora environment

The supported Intern-S2 397B environment uses Transformers **5.2.0** exactly;
newer releases are not covered by this tested configuration. On Aurora, the
`--intern-s2` environment variant installs that version:

```bash
module purge
module use /opt/aurora/26.26.0/modulefiles
module load oneapi/release/2025.3.1
module load mpich/prd/5.0.0.aurora_test.51a9474
module load frameworks/2025.3.1
export VENV_PATH=/flare/GenesisHackathonOct26/$USER/prism-envs/py3.12-intern-s2
bash tools/build_aurora_env.sh --intern-s2
source "$VENV_PATH/bin/activate"
```

Keep `VENV_PATH` exported for the launcher, or put it in your ignored local
`.env`. The launcher below uses `--use-shared-venv`. Load the pinned module
before activating the environment. This Transformers variant is not compatible
with vLLM's declared version range; vLLM is not needed for this tutorial. See
[Aurora operations](../../platforms/aurora_operations.md) for module details.

## Kestrel: single NVIDIA H100

A single-H100 CUDA health check passed on 2026-12-10 using Kestrel's
`pytorch/2.11.0` module, Python 3.12.13, CUDA 13.2, and Transformers 5.2.0.
Use a private venv over the site installation, not the Aurora environment
builder or `requirements/base.txt`. This time-series-only path does not need
the Walrus submodule.

From the checkout on an allocated H100 compute node:

```bash
module load pytorch/2.11.0
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -c requirements/kestrel-scits.txt \
    -r requirements/kestrel-scits.txt
python -m pip install -e . --no-deps
python -m pip check
prism --help
```

The requirements constrain the site PyTorch/TorchVision versions to prevent
replacement with PyPI wheels. They are specific to this module, not a general
CUDA environment or the CI/vLLM dependency set. Runtime `torch.__version__`
is `2.11.0a0+git70d99e9`; its pip metadata reports `2.11.0`.
The `pytorch/2.10.0` module was unsuitable for dependency resolution during
this check: its installed TorchVision required PyTorch 2.12.

Load the same module **before** activating the venv in every new shell.
Explicitly set the Hub cache too: an inherited `HF_HUB_CACHE` takes precedence
over `HF_HOME` and can otherwise send downloads to a different cache.

```bash
export HF_HOME="$PWD/_local/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export PRISM_DATA_ROOT="$PWD/_local/data"
```

Stage the model and encoder as below, but use these local paths rather than
Aurora's `/flare` paths. Cache the **complete** OLMo snapshot with
`huggingface_hub.snapshot_download("allenai/OLMo-1B-0724-hf")`: a filtered
download missing even the model card failed the installed Hub's offline
snapshot validation. After staging, set `HF_HUB_OFFLINE=1` for training.
Public model/data downloads can use Hugging Face without contacting GitHub.

The check used the real pretrained OLMo-1B and extracted Intern-S2 encoder,
64 real forecast examples across eight tasks (55 train / 9 held out), and
the native trainer on `cuda` with one process, batch size 2, and accumulation 1.
It completed 50 BF16 steps, saved steps 25 and 50, strictly reloaded step 50,
and produced finite `(1, 720, 10, 3)` forecasts for all nine held-out samples.
The focused SciTS suite passed 163 tests. This establishes single-GPU
functionality, not multi-node support or full-corpus forecast quality.

The [training launcher](training.md) and notebook launch cells remain
Aurora/PBS-specific; do not run them unchanged on Kestrel. For Slurm batch
jobs on Kestrel, use `tools/launch_kestrel.py` as described in
[Running PRISM on Kestrel](../../platforms/running_on_kestrel.md). For an
interactive single-GPU CUDA run,
invoke `python -m torch.distributed.run --standalone --nproc_per_node=1 -m
src.train` with `USE_NATIVE_DDP=1`, `training.device=cuda`, and a local
modality-aware dataset configuration. The notebook's evaluation cell also
selects XPU or CPU only; explicitly select `DEVICE = "cuda:0"` and use
`torch.autocast("cuda", dtype=torch.bfloat16)` when adapting it to H100.

Some public SciTS metadata references absent upstream files: the health-check
subset excluded 5,570 ENG02 records whose input or target was absent from the
Hugging Face file listing. Validate source paths before attempting a full
conversion; the 64-example subset is not a full tutorial dataset.

## Set model paths and access

Choose shared cache locations visible from compute nodes. Set `HF_TOKEN` in
your local ignored `.env` or through your site's secret manager; the extraction
script reads it from the environment or `.env`. For the Genesis hackathon, use
`GenesisHackathonOct26` as the project in paths and job submissions.

```bash
export HF_HOME=/flare/GenesisHackathonOct26/$USER/huggingface
```

Make sure the public `allenai/OLMo-1B-0724-hf` checkpoint is also present in the shared
Hugging Face cache before launching a job that cannot access the network.

## Extract the time-series encoder

The extractor defaults to the 35B repository, so specify the 397B repository
explicitly. `--encoder-only` avoids downloading Intern-S2's separate native
forecaster, which this PRISM preset does not use.

```bash
python applications/timeseries/extract_intern_s2_timeseries.py \
    --repo-id internlm/Intern-S2-Preview-397B \
    --output-dir "$HF_HOME/intern-s2-preview-397b-timeseries" \
    --code-dir "$HF_HOME/intern-s2-preview-397b-timeseries/source" \
    --encoder-only

test -s "$HF_HOME/intern-s2-preview-397b-timeseries/model.safetensors"
```

The extractor writes upstream code files into `--code-dir`. Keeping that path
outside the checkout avoids overwriting PRISM's locally maintained,
vendored encoder implementation.

Next: [prepare the forecast data](data.md).
