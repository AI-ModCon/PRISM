# BioReason + BioReason-Pro on Olmo-3-7B-Think, no LoRA: replication recipe

How to go from `allenai/Olmo-3-7B-Think` to

1. **BioReason** (DNA/KEGG): projector warm-up, no-LoRA SFT, RL;
2. **BioReason-Pro** (protein + GO graph): modality alignment (projector), then no-LoRA SFT.

Everything runs on one Aurora node (12 XPU tiles, one rank per tile). Paths use `<project>` and `$USER`; set
them to your allocation. Hyperparameters are quoted from the YAMLs in `src/conf/` and from the Hydra
`overrides.yaml` of the runs that produced the results, not from memory.

> **Read this before you start: what has and has not been run at 7B**
>
> | Stage | Status at 7B, no LoRA |
> |---|---|
> | Projector warm-up (`bioreason_projector`) | Run (500 steps, tag `7b-20261119`). **The M0 baseline did not start from it**: M0 was trained single-stage (projector random init, trained jointly with the backbone). The projector stage is documented as optional. |
> | SFT (`bioreason_sft_full_7b`) | Run, 500 steps. This is **M0**. |
> | RL (`bioreason_grpo_full`) | **Not run at 7B.** The config exists and ran at 1B for 60 steps (a smoke test). The 7B GRPO run (240 steps) used **LoRA** (`bioreason_grpo`). Section 5 lists what is unverified for a 7B no-LoRA RL run. |
> | Pro Stage A (`bioreason_pro_align`) | Run, 1500 steps (A1, encoders frozen). |
> | Pro Stage B (`bioreason_pro_sft_full`) | Run, 1000 steps, two variants: B1 (projectors frozen), B2 (projectors trained). |

## 1. Environment

### 1.1 Layout

| Variable | Meaning | Example |
|---|---|---|
| `PRISM_DATA_ROOT` | Arrow datasets | `/lus/flare/projects/<project>/$USER/cache` |
| `PRISM_OUTPUT_ROOT` | eval outputs | `/lus/flare/projects/<project>/$USER/output` |
| `PRISM_CKPT_ROOT` | checkpoints (about 13 GB each at 7B, keep off `/home`) | `/lus/flare/projects/<project>/$USER/modcon/checkpoints` |
| `HF_HOME` | offline HF cache (`hub/`, `datasets/`) | `/flare/<project>/$USER/cache/model_weights` |
| `PRISM_VENV` | Python venv | `/flare/<project>/$USER/prism-envs/bioreason-fw2026.1` |

### 1.2 Python venv (build once, on a login node)

The compute nodes use the `frameworks/2026.1.0` module (PyTorch XPU, transformers 5.x). The venv adds only what
the module lacks. Do not use the repo's `.venv`; it carries a CUDA torch build.

```bash
module use /soft/modulefiles
module load frameworks/2026.1.0
uv venv --system-site-packages -p "$(which python)" $PRISM_VENV
source $PRISM_VENV/bin/activate
uv pip install wandb braceexpand==0.1.7
uv pip install --no-deps webdataset==1.0.2 torchao==0.5.0
# GRPO needs torchtune.dev.rl, which the PyPI wheel lacks; use the fork:
git clone https://github.com/n-getty/torchtune-aurora.git $(dirname $PRISM_VENV)/torchtune-aurora
uv pip install --no-deps -e $(dirname $PRISM_VENV)/torchtune-aurora
```

DeepSpeed (needed for no-LoRA at 7B, section 3) comes with the frameworks module; `DEEPSPEED_ZERO_STAGE=2`
switches the trainer to Accelerate + DeepSpeed.

**ESM3 package (Pro stages only).** `esm>=3.2.1` conflicts with other pins, so install it separately and put it on
`PYTHONPATH`:

```bash
pip install --no-deps --target $(dirname $PRISM_VENV)/extra-libs/esm3 esm
# re-add the dependencies --no-deps strips (biopython, biotite, ...) into the same directory
export EXTRA_PYTHONPATH=$(dirname $PRISM_VENV)/extra-libs/esm3
```

The launcher forwards `EXTRA_PYTHONPATH` to every rank. Check with `python -c "import esm"` under that path.

### 1.3 Known constraints (silent failures, check these)

- **Network.** Compute nodes only reach the internet through the ALCF proxy and every launcher runs with
  `HF_HUB_OFFLINE=1`. Download everything on a login node first (section 2).
- **NT-2.5B, not NT-v2.** The tokenizer and model must be `InstaDeepAI/nucleotide-transformer-2.5b-multi-species`
  (NT v1). NT-v2 remote code does not load on transformers 5.
- **`d_dna: 2560`** in the model YAML. Any other value inserts a random, frozen `Linear(2560, d)` in front of the
  projector.
- **Tokenizer.** `tokenizers/prism-olmo-3-7b-think-interleaved` (Think vocabulary plus the DNA tokens at ids
  100290-100293). Do not use the Instruct-derived tokenizer: ids 100266-100275 differ. The protein and GO tokens
  (`<prot_start/end>`, `<go_start/end>`) are not in the file; the model registers them at start-up with a seeded,
  grow-only embedding resize.
- **Sequence length.** `MAX_SEQ_LENGTH=4096` for DNA (two 1024-token DNA slots plus text); the launcher sets 4400 for
  the Pro preset (text cap 3072, plus 1026 protein and 200 GO tokens).
- **HF refs.** If you download by commit hash, write `refs/main` or offline loading fails.
- **LR schedule under DeepSpeed.** Runs before commit `247b40d` stretch the schedule by the rank count (12x). See
  [lr_schedule_deepspeed.md](lr_schedule_deepspeed.md). All results quoted here are from the fixed code (tags `fixlr`).

## 2. Downloads (login node)

Set `export HF_HOME=...` first, then fetch with `huggingface-cli download` or `datasets`.

| Item | Source | Used by |
|---|---|---|
| Backbone | `allenai/Olmo-3-7B-Think` | all |
| DNA encoder | `InstaDeepAI/nucleotide-transformer-2.5b-multi-species` | all |
| KEGG DNA/disease data | `wanglab/kegg` (train, val, test) | BioReason stages |
| Protein encoder | `biohub/esm3-sm-open-v1` | Pro |
| Protein reasoning data | `wanglab/bioreason-pro-sft-reasoning-data` (train, 117,002 rows) | Pro |
| GO term embeddings | `wanglab/bioreason-pro-go-embeddings` (one 2560-d vector per term) | Pro |
| GO ontology | `go-basic.obo`, shipped in the BioReason-Pro repo at `bioreason2/dataset/go-basic.obo` | Pro |
| GO encoder weights (optional but used for A1) | `wanglab/bioreason-pro-rl`, file `go_encoder.pt` | Pro |
| Protein test data (eval only) | `wanglab/bioreason-pro-test-data` | Pro evals |

The BioReason-Pro projectors in those releases map into Qwen's 2560-d space and are not reusable; only the GO
encoder weights are loaded.

## 3. Data preprocessing

### 3.1 KEGG Arrow shards

The trainer reads local Arrow shards from `${PRISM_DATA_ROOT}/dna_local_shards/kegg` (path set in
`src/data/datasets_config.json`, entry `dna_bioreason`). Write them once per split:

```bash
python applications/bioreason/helpers/download_bioreason_dna_datasets.py --dataset kegg \
    --output-dir $PRISM_DATA_ROOT/dna_local_shards --split train
python applications/bioreason/helpers/download_bioreason_dna_datasets.py --dataset kegg \
    --output-dir $PRISM_DATA_ROOT/dna_local_shards_val --split val
python applications/bioreason/helpers/download_bioreason_dna_datasets.py --dataset kegg \
    --output-dir $PRISM_DATA_ROOT/dna_local_shards_test --split test
```

Check the split names the `wanglab/kegg` loader exposes (`val` is the name the training YAML uses; I did not
re-run these three commands). The train split has 1,159 samples; the KEGG test split used for evaluation has 146 (majority class 16.4%).
The launcher checks for `dna_local_shards/kegg/dataset_info.json` and exits if it is missing.

Rendering is done on the fly: reference and variant DNA are spliced at `<dna_ref_start/end>` and
`<dna_var_start/end>`, 1024 NT tokens each, truncated to 1024 nucleotides per side of the variant. The loss is on
the assistant span only: `<think>\n{reasoning}\n</think>\n\nAnswer: <answer>{answer}</answer><|endoftext|>`.

### 3.2 GO embeddings (Pro)

BioReason-Pro ships about 43k small `GO_xxxxxxx.safetensors` files. Reading them on every rank from Lustre is slow,
so pack them into one file:

```bash
python applications/bioreason/helpers/pack_go_embeddings.py \
    --src <dir of GO_*.safetensors> --out $PRISM_DATA_ROOT/bioreason_pro/go_embeddings.pt
cp <BioReason-Pro>/bioreason2/dataset/go-basic.obo $PRISM_DATA_ROOT/bioreason_pro/go-basic.obo
```

The Pro launcher defaults to `GO_OBO_PATH=.../cache/bioreason_pro/go-basic.obo` and
`GO_EMBEDDINGS_PATH=.../cache/bioreason_pro/go_embeddings.pt`; override both if you use another directory.

### 3.3 Protein reasoning data (Pro)

No preprocessing step. `src/conf/data/bioreason_pro.yaml` enables the `protein_bioreason_pro` entry
(`wanglab/bioreason-pro-sft-reasoning-data`, read from the HF cache) and disables the DNA entry, so Pro batches
are protein-only. Each prompt carries the sequence (one ESM3 slot, up to 1024 residues plus 2 delimiter tokens),
200 GO-graph tokens, and the text hints (InterPro, PPI, GO-GPT predictions). Hint dropout is off by default; it is
controlled by `HINT_DROP_ALL` and `HINT_DROP_GOPRED` in the launcher and was not used for the reported runs.

## 4. Training: BioReason (DNA)

All stages use `applications/bioreason/scripts/training/submit_bioreason_sft.sh` (or the projector launcher),
`MODEL=prism_olmo3_7b_bioreason`, 12 ranks, per-rank batch 1, gradient accumulation 1 (12 samples per step).
Submit with `qsub -A <project> -v ...`. Raise the PBS walltime above the 6 h default for the longer stages.

Model preset `src/conf/model/prism_olmo3_7b_bioreason.yaml`: Olmo-3-7B-Think backbone, frozen NT-2.5B encoder
(`d_dna: 2560`), a 2-layer MLP projector (`projector_hidden_mult: 1`, `projector_num_layers: 2`) into d_model 4096.

### 4.1 Stage 1 (optional): projector warm-up

Trains only the DNA projector; backbone and NT frozen; answer-only targets (`use_reasoning_traces: false`).

```bash
MODEL=prism_olmo3_7b_bioreason RUN_ID=BIOREASON-PROJECTOR-KEGG RUN_TAG=7b-<date> \
MAX_STEPS=500 WARMUP_STEPS=50 SAVE_EVERY=250 \
  qsub -A <project> applications/bioreason/scripts/training/submit_bioreason_projector.sh
```

| Setting | Value |
|---|---|
| Config | `bioreason_projector` (`max_steps` 100 in the YAML; raised to 500 for the run) |
| LR | `lr_connector` 5e-5, cosine, warmup 50, weight decay 0.01 |
| Step time | about 1.7 s, 1.9k tokens/s per node; about 15 min for 500 steps |
| Output | `${PRISM_CKPT_ROOT}/BIOREASON-PROJECTOR-KEGG/<tag>/checkpoints/step_final` |

Pass this checkpoint to Stage 2 with `STAGE1_CKPT=<dir>` if you want the staged recipe. **M0 did not**: it is the
single-stage variant (the projector starts from random init), as in the original BioReason.

### 4.2 Stage 2: no-LoRA SFT (this is M0)

Backbone and projector train; NT frozen. DeepSpeed ZeRO-2 shards the AdamW state (about 87 GB at 7B, over one tile);
the engine keeps fp32 master weights, so the backbone stays bf16 (`fp32_trainable_weights: false`).

```bash
MODEL=prism_olmo3_7b_bioreason TRAINING_CFG=bioreason_sft_full_7b \
RUN_ID=BIOREASON-SFT-KEGG-NOLORA-7B RUN_TAG=m0-<date> \
DEEPSPEED_ZERO_STAGE=2 MAX_STEPS=500 \
  qsub -A <project> applications/bioreason/scripts/training/submit_bioreason_sft.sh
# staged variant: add STAGE1_CKPT=<projector run>/checkpoints/step_final
```

| Setting | Value |
|---|---|
| Config | `bioreason_sft_full_7b` over `bioreason_sft_full` over `bioreason_sft` |
| Steps / warmup | 500 / 50 (cosine to 0, `min_lr_ratio` 0), about 5 epochs of the 1,159 train samples |
| LR | backbone `lr_llm` 1e-5, projector `lr_connector` 5e-5 (`bioreason_sft_full.yaml`) |
| Batch | 1 per rank x 12 ranks, `max_text_length` 1024, `max_dna_length` 1024 |
| Precision | bf16 backbone, DeepSpeed fp32 master weights and sharded optimizer |
| Trainable | all backbone weights and the DNA projector; NT-2.5B frozen |
| Step time | about 16.8 s (9.6k tokens per step, 570 tok/s per node); about 2.3 h for 500 steps |
| Output | `checkpoints/step_final/model.safetensors`, trained tensors only |

Sanity check the LR: it must reach the peak at step 50 and be near 0 at step 500 (section 1.3).
Evaluate with `applications/bioreason/eval_kegg_aurora.py` (section 7).

### 4.3 Stage 3: RL (GRPO)

The no-LoRA RL preset is `bioreason_grpo_full` (backbone and projector trainable, fp32 backbone with bf16 autocast,
`lr_llm` 1e-6, `lr_connector` 1e-5). Launcher: `submit_bioreason_grpo_aurora.sh`, which starts from the SFT
checkpoint through `STAGE1_CKPT` (`training.resume_weights_only`).

```bash
MODEL=prism_olmo3_7b_bioreason TRAINING_CFG=bioreason_grpo_full \
RUN_ID=BIOREASON-GRPO-KEGG-NOLORA-FULL RUN_TAG=<tag> \
STAGE1_CKPT=<M0 run>/checkpoints/step_final \
NUM_GENERATIONS=8 MAX_COMPLETION=800 MAX_STEPS=240 SAVE_EVERY=20 \
EXTRA_HYDRA="training.batch_size=1 training.gradient_accumulation_steps=3 training.grpo_rollout_chunk=2 training.grpo_backward_chunk=1" \
  qsub -A <project> applications/bioreason/scripts/training/submit_bioreason_grpo_aurora.sh
```

The settings above are those of the 7B LoRA GRPO run, with the config swapped to `bioreason_grpo_full`.

Shared GRPO settings (`bioreason_grpo.yaml`): 8 generations per prompt, max completion 800 tokens, temperature 1.0,
top-p 0.95, top-k 20, beta 0 (no KL), 5 rewards (`xmlcount`, `soft_format`, `strict_format`, `concise`,
`correctness`), group-normalised advantages, grad clip 1.0, cosine schedule with warmup 30, 12 ranks with averaged
gradients. The 7B memory knobs were `grpo_rollout_chunk=2` (4 OOMs on a 64 GB tile) and `grpo_backward_chunk=1`.
One step took about 500 s at 36 groups per step, so 240 steps are about 33 h; request 48 h.

The format-reward regex fix (SFT target is `</think>\n\nAnswer: <answer>`; the old regex expected
`</think>\s*<answer>` and scored 0) is in the branch; do not revert it.

## 5. RL at 7B without LoRA: unverified

`bioreason_grpo_full` has been run only on the 1B model for 60 steps. Before a 7B run, check:

1. **Memory.** Full fine-tuning in fp32 (`fp32_trainable_weights: true`) needs about 28 GB of weights plus AdamW state
   (about 56 GB more) per rank under DDP, plus a rollout. That does not fit a 64 GB tile. The GRPO trainer
   (`ZoneDTrainer`) uses DDP, not DeepSpeed, so ZeRO-2 sharding as in SFT is not wired in. Expect to need that
   change, or an 8-bit or sharded optimizer, before this runs.
2. **Reference policy.** The trainer takes a `deepcopy(model)` for log-probs even with beta 0; this costs another
   model copy.
3. **Checkpoint format.** The LoRA GRPO run saves only `lora_adapter.pt`; the no-LoRA preset saves
   `model.safetensors`. The evaluator and the Pro merge step read the latter.

I have not measured any of this at 7B. Treat the command in 4.3 as the intended invocation, not a validated one.

## 6. Training: BioReason-Pro (protein + GO)

Model preset `src/conf/model/prism_olmo3_7b_bioreason_pro.yaml` adds to the DNA preset: ESM3-sm-open (frozen, block-37
features, `d_protein: 1536`, `max_protein_length: 1024`, layer-norm input), a protein projector, the GO graph encoder
(GAT plus cross-attention reducer, 200 GO tokens) and its projector. Padded protein slots are masked from attention.
Use `EXTRA_HYDRA="+data=bioreason_pro"` for every Pro stage.

Common environment for both stages:

```bash
export MODEL=prism_olmo3_7b_bioreason_pro
export EXTRA_HYDRA="+data=bioreason_pro"
export EXTRA_PYTHONPATH=$(dirname $PRISM_VENV)/extra-libs/esm3
export GO_OBO_PATH=... GO_EMBEDDINGS_PATH=...
export GO_ENCODER_WEIGHTS=$HF_HOME/hub/models--wanglab--bioreason-pro-rl/snapshots/<sha>/go_encoder.pt
export DEEPSPEED_ZERO_STAGE=2
```

### 6.1 Stage A: modality alignment (projector)

Starts from M0. The backbone, ESM3, NT and the DNA projector are frozen. The protein projector and GO projector
train; the GO encoder is frozen (A1: `TRAINABLE_ENCODERS=none`, initialised from `go_encoder.pt`).

```bash
TRAINING_CFG=bioreason_pro_align TRAINABLE_ENCODERS=none \
STAGE1_CKPT=<M0 run>/checkpoints/step_final \
RUN_ID=BIOREASON-PRO-ALIGN-A1-ENCFROZEN RUN_TAG=fixlr-<date> \
  qsub -A <project> -l walltime=04:00:00 applications/bioreason/scripts/training/submit_bioreason_sft.sh
```

| Setting | Value |
|---|---|
| Config | `bioreason_pro_align` (`frozen_projectors: ["dna"]`, `freeze_llm: true`, `freeze_vit: true`) |
| Steps / warmup | 1500 / 150, cosine, save every 250 |
| LR | `learning_rate` 1e-4, `lr_connector` 1e-4 |
| Loss | assistant-only CE on `<think>` + answer (`use_reasoning_traces: true`) |
| Step time | about 6.5 s (27.6k tokens per step, 4.3k tok/s per node); about 2.7 h |

The GO encoder can instead be trained (A3: `TRAINABLE_ENCODERS=go_graph`, the YAML default); the B stages below
continue from A1.

### 6.2 Stage B: no-LoRA SFT

The checkpoint of a stage holds only the tensors that stage trained, so Stage B starts from M0 overlaid with the
Stage A tensors. The launcher does this when `INIT_BASE_CKPT` is set (`helpers/merge_checkpoints.py`, overlay wins on
name clashes) and writes the result to `<run>/init_merged`.

```bash
# B2: protein + GO projectors train with the backbone (DNA projector frozen)
TRAINING_CFG=bioreason_pro_sft_full TRAINABLE_ENCODERS=none FREEZE_CONNECTOR=false \
INIT_BASE_CKPT=<M0 run>/checkpoints/step_final \
STAGE1_CKPT=<A1 run>/checkpoints/step_final \
RUN_ID=BIOREASON-PRO-SFT-B2-PROJTRAIN RUN_TAG=fixlr-from-A1 \
  qsub -A <project> -l walltime=08:00:00 applications/bioreason/scripts/training/submit_bioreason_sft.sh

# B1: all projectors frozen; only the backbone trains
... FREEZE_CONNECTOR=true RUN_ID=BIOREASON-PRO-SFT-B1-PROJFROZEN ...
```

| Setting | Value |
|---|---|
| Config | `bioreason_pro_sft_full` over `bioreason_sft_full_7b` (no LoRA, ZeRO-2) |
| Steps / warmup | 1000 / 50, save every 250 |
| LR | backbone `lr_llm` 1e-5, projectors `lr_connector` 5e-5 (B2 only; B1 has none trainable) |
| Frozen | ESM3, NT, DNA projector, GO encoder |
| Step time | about 20.5 s (27k tokens per step, 1.3k tok/s per node); about 5.7 h per run |
| Data | protein reasoning only, no DNA replay (mixed protein/DNA batches need per-sample handling in the collator) |

B1 and B2 differ only in `freeze_connector`. In the reported evaluation they were indistinguishable on retained
ability, so treat the choice as a research variable, not a requirement.

## 7. Evaluate the result

- **KEGG (DNA):** `applications/bioreason/scripts/eval/submit_eval_kegg_aurora.sh`, test split, 146 items; run with
  real, shuffled and blank DNA. In our runs M0, B1 and B2 reached 82.9, 85.6 and 83.6% with real DNA and about the
  same with shuffled or blank DNA, so the DNA is not being used. Run this control on your own replica.
- **Protein/GO:** `eval_protein_aurora.py` with `helpers/cafa_score.py` (see [protein_eval.md](protein_eval.md);
  needs `cafaeval`).
- **Retained general ability:** `eval_general_aurora.py` (HellaSwag, MMLU-Pro biology) and `eval_drift_aurora.py`
  (perplexity, KL, calibration), summarised by `helpers/retained_ability_report.py` and `helpers/drift_report.py`.
  Weight drift: `helpers/weight_drift.py`.

## 8. Run order and cost (one node each, 12 tiles)

| Step | Config | Steps | About node-hours |
|---|---|---|---|
| 1 (optional) | `bioreason_projector` | 500 | 0.25 |
| 2 | `bioreason_sft_full_7b` (M0) | 500 | 2.3 |
| 3 | `bioreason_grpo_full` (not validated at 7B) | 240 | about 33 if the LoRA step time holds; unknown for full FT |
| 4 | `bioreason_pro_align` (A1) | 1500 | 2.7 |
| 5 | `bioreason_pro_sft_full` (B1 and/or B2) | 1000 | 5.7 each |

The Pro stages start from M0 (step 2), not from the RL checkpoint. If you want Pro on top of the RL model, pass the
RL checkpoint as `INIT_BASE_CKPT` and `STAGE1_CKPT`; that combination has not been run.

## 9. PBS notes

- Submit with `qsub -A <project>`; the allocation is not hardcoded.
- A user can hold about 5 jobs including queued ones; submit with a retry loop if you queue more.
- Debug queue: 1 h maximum.
- The launcher header sets 6 h on the `capacity` queue; set `-l walltime` for the longer stages.
- Do not `pkill -f` a pattern that matches your own command line.
