# BioReason / BioReason-Pro experiment plan (week of 2026-12-14)

Status: draft, nothing here has been launched. Step times and node-hours for Olmo-7B come from past `perf.jsonl` files;
every figure for Inkling-2-Mini and Olmo-3-32B is an extrapolation and is marked as such.

Constraint for all experiments: **no LoRA**. Only model weights are unfrozen (no adapters).

## 1. Naming

| Prefix | Model | Stages |
|---|---|---|
| `O` | Olmo-3-7B-Think, untouched | baseline |
| `O_A1..3` | Olmo-7B + BioReason (DNA) | A1 projector, A2 SFT, A3 RL |
| `O_B1..3` | `O_A3` + BioReason-Pro (protein, GO) | B1 alignment, B2 SFT, B3 RL |
| `I`, `I_A*`, `I_B*` | same chain on Inkling-2-Mini | |
| `T`, `T_A1..3` | Olmo-3-32B-Think + BioReason, projector only | |

Earlier runs used "B1/B2" for projectors frozen/trained in Pro SFT. Here that is `O_B2f` / `O_B2t`.
Earlier runs map approximately: M0 ~ `O_A2` (but skipped the projector stage and started from random projector),
old Stage A1 ~ `O_B1` (but started from M0, not from RL), old B1/B2 ~ `O_B2f`/`O_B2t`.

## 2. Model table

| Exp | Label | Starts from | Trainable | Existing config / launcher | Status | Node-h (est.) |
|---|---|---|---|---|---|---|
| 1 | `O_A1` | `O` | DNA projector | `bioreason_projector` | run before (500 steps, 1.7 s/step) | 0.25 |
| 1 | `O_A2` | `O_A1` | backbone + DNA projector | `bioreason_sft_full_7b`, ZeRO-2 | run before without A1 start (16.8 s/step) | 2.3 |
| 1 | `O_A3` | `O_A2` | backbone + projector | `bioreason_grpo_full` | **never run at 7B**; memory problem (3.1) | unknown |
| 1 | `O_B1` | `O_A3` | protein + GO projectors | `bioreason_pro_align` | run before, from M0 (6.5 s/step, 1500 steps) | 2.7 |
| 1 | `O_B2f/t` | `O_B1` | backbone (+ projectors for `t`) | `bioreason_pro_sft_full` | run before, from M0 (20.5 s/step, 1000 steps) | 5.7 each |
| 1 | `O_B3` | `O_B2*` | backbone | none | **no reward, config or protein GRPO data path** | unknown |
| 2 | `I_A*`, `I_B*` | chain | all weights | none | **no modality support in the Inkling stack** | see 3.2 |
| 3 | `T_A1..3` | `T` | projector only | none | **no 32B preset; weights not cached** | see 3.3 |

## 3. Plans and risks per experiment

### 3.1 Experiment 1: Olmo-7B, A then B

- `O_A1`, `O_A2`: no new code. Chain with `STAGE1_CKPT` (A1 -> A2). Note this makes `O_A2` different from M0.
- `O_A3` (RL, no LoRA): `ZoneDTrainer` uses DDP. fp32 weights (28 GB) plus AdamW state (56 GB) per rank do not fit a
  64 GB tile, and the trainer also keeps a `deepcopy` reference model. Needs ZeRO-2/3 in the GRPO trainer, or a
  sharded/8-bit optimizer, and the reference copy dropped or sharded when beta = 0. Unvalidated; expect 1-2 days
  of engineering plus a smoke run. A 7B LoRA GRPO step took ~500 s (36 groups); no-LoRA step time is unknown.
- `O_B1`..: starting Pro stages from an RL checkpoint has not been run. The merge helper takes backbone tensors from
  `INIT_BASE_CKPT`; this works if `O_A3` saves `model.safetensors` (no-LoRA preset does).
- `O_B3`: needs a reward (e.g. CAFA-style F-max on GO terms plus a format reward), a protein-aware GRPO data path and
  an eval. Design first; no compute this week.

### 3.2 Experiment 2: Inkling-2-Mini, no LoRA

- Known: 26B looped MoE; teammate stack at `/flare/ModCon/ngetty/` (venv `inkling2-xpu-nightly`), LoRA + FSDP2 over
  12 tiles. Throughput 570-3,900 tok/s/node by config; real RL runs ~2.3-2.5k tok/s/node.
- No-LoRA memory (my arithmetic, not measured): bf16 weights 52 GB + grads 52 GB + fp32 Adam moments 208 GB + fp32
  master 104 GB = ~416 GB. A node has 12 x 64 GB = 768 GB, so ZeRO-3/FSDP2 full sharding leaves ~29 GB per tile for
  activations and gathered layers. Possible in principle on one node, tight, and untested. Options if it does not
  fit: 8-bit or bf16-state optimizer (~210-260 GB), CPU optimizer offload, or two nodes.
  (An earlier estimate in this session called full fine-tuning at 26B infeasible; that assumed no sharding across
  tiles and should be treated as superseded by this arithmetic until measured.)
- Unknowns: how the MoE experts and looped blocks shard under FSDP2, tokenizer and embedding size, whether the stack
  can splice external embeddings at all.
- Work, in order: (1) reproduce a text-only no-LoRA step on one node and measure memory; (2) port the NT encoder,
  projector and splice tokens; (3) add ESM3 and the GO graph encoder for `I_B`. Budget 3-5 engineering days for
  (1)-(2); no confidence interval, since I have not read that code.

### 3.3 Experiment 3: Olmo-3-32B-Think, projector only

- Only the projector is unfrozen in every stage (A1 projector, A2 SFT, A3 RL). The comparison target is
  Sage_SciPerception and its training approach; I do not know that model, so the comparison protocol is open.
- Work: download weights on a login node (~64 GB bf16); build a tokenizer from the 32B vocabulary (do not reuse the
  7B one: special-token ids may differ); add a `prism_olmo3_32b_bioreason` preset; shard the frozen backbone across
  the 12 tiles (ZeRO-3 or FSDP) since 64 GB of weights fills one tile.
- Estimates (guesses): ~4.5x the 7B step time -> A1 and A2 a few node-hours each. RL: 7B LoRA GRPO was ~500 s/step,
  so 32B is likely >30 min/step; a full 240-step run is >100 h and is out of scope this week.
  With only the projector trained, the rollout backward is cheap but generation dominates.

## 4. Tentative schedule (written for one node; with more than 3 nodes, Experiments 1, 2 and 3 run in parallel)

| Day | Work |
|---|---|
| Mon 12-14 | Launch `O_A1` then `O_A2` (~3 h). Start `O_A3` ZeRO work. Start 32B download and preset. Inkling text-only no-LoRA memory test. |
| Tue 12-15 | `T_A1`/`T_A2` smoke tests with sharding. Evaluate `O_A2`. Continue `O_A3` and Inkling port. |
| Wed 12-16 | `O_A3` smoke test, then a capped run (~100 steps). `T_A1` full. |
| Thu 12-17 | `T_A2` full. `O_B1` if `O_A3` finished. Inkling `I_A1` smoke test. |
| Fri 12-18 | `O_B2f` and `O_B2t` (~11 h). Evals. |
| After | `O_B3` design, Inkling stages, 32B RL probe, Sage_SciPerception comparison. |

Roughly 40-50 node-hours if nothing fails. This is not a commitment: `O_A3` gates the rest of Experiment 1.

## 5. Evaluation for every model

- KEGG test (146 items) with real, shuffled and blank DNA. Earlier M0/B1/B2 scored about the same under all three, so
  gate each stage on the real-vs-shuffled gap, not accuracy alone.
- Retained ability: HellaSwag and MMLU-Pro biology, forgetting bar = 5% drop in retained ability (resolves ~3-4 points).
- Drift probes: perplexity, KL to base, weight drift, calibration (helpers in `applications/bioreason/helpers/`).
- Pro stages: CAFA-style scoring (`helpers/cafa_score.py`).

## 6. Decisions (from the user, 2026-12-14)

- Experiment 3 trains the projector only, in projector alignment, SFT and RL.
- `O_A3`: no LoRA fallback. Schedule time to find a no-LoRA RL solution (ZeRO-2/3 in the GRPO trainer, reference-copy
  handling). If it still does not fit, report back rather than substituting LoRA.
- Inkling no-LoRA: try two nodes first (sharded state about 208 GB per node by the arithmetic in 3.2, leaving room for
  activations). Needs multi-node launch work on top of the modality port.
- More than 3 nodes can run concurrently (exact number not given), so Experiments 1, 2 and 3 can run in parallel.
  The PBS limit of about 5 jobs per user, counting queued ones, still applies.

## 7. Open questions

1. Exact node count and allocation name, and the walltime limits of the queues you will use.
2. Sage_SciPerception: paper or checkpoint, benchmark and metric to compare on.
3. Pro RL (`O_B3`, `I_B3`): reward definition and held-out set.
4. Should `O_B1` start from `O_A3`, or from `O_A2` if RL is late?
5. Inkling has its own tokenizer and prompt format: keep our `<answer>yes/no</answer>` / KEGG target format?
6. ~~Inkling stack access~~ Resolved: I may copy `/flare/ModCon/ngetty/` but never edit the source. All edits go on a copy under `/flare/ModCon/abalaji/`.
