# Omnimodal matched-task interference, joint training, and merging

## Scope, core question, and decision criteria

Starting from one base language model and
training on crystal-structure, time-series, and DNA tasks alongside general
language retention. This document is a plan for "Part 1". "Part 2": Sequential acquisition, experience
replay, and other native scientific generation are deferred to
[Part 2: Sequential acquisition, replay, and native generation](./omnimodal_sequential_replay_plan.md)
(P4–P6).

The broader study below discusses ALM Gen; the initial
[Milestone 1 scope](#m1-scope)
stops at ALM Edit and defers ALM Gen.

The core scientific question of Part 1 is:

> **Can a shared multi-task scientific LLM match independent frozen-LLM
> connectors and task specialists on both language outputs and modality-native
> scientific outputs—without sacrificing any scientific capability or base
> language performance—and when
> does updating shared LLM weights pay for itself?**

Recent work such as [AI Mindmeld (AIMM)](https://polymathic-ai.org/papers/aimm.pdf)
([Golkar et al., 2026](#ref-golkar2026)) shows that independently trained connectors into a frozen
LLM can compose representations at inference time (with stronger gains on larger
LLMs, though hurting on smaller ones and trading off unseen tasks). We ask a complementary training-time
question of **parameter sharing** in the **multi-task** setting: when all
training data are available, does updating shared LLM weights beat assembling
independent frozen-LLM connectors or merging specialist updates—at matched task
exposure and cost—and does that answer change with base LLM scale?

This plan is designed to separate four practically distinct outcomes:

1. **Frozen connectors already suffice:** independently trained 2-task
   per-modality connectors assembled around a frozen LLM meet every scientific
   and language margin, making shared-backbone adaptation unnecessary for these
   tasks.
2. **Data dilution:** a joint model underperforms only because each task saw
   fewer examples/tokens than its specialist.
3. **Shared-backbone interference (or benefit):** updating shared LLM weights
   (static or adaptive-loss joint training) either beats frozen connectors or
   leaves a persistent gap even at matched task exposure.
4. **Merge-recoverable capability:** separately trained updates to the shared
   backbone from the same base checkpoint can be combined into one model that
   recovers specialist performance.

### Predeclared decision criterion

Define success **before** running sweeps:

- **Qualify the specialists first (no-LLM references):** use task-appropriate
  non-LLM baselines for the scientific-output tasks on matched data and splits.
  Train direct encoder-to-task-head predictors for the numerical tasks; for
  text-to-crystal generation, predeclare a comparable non-LLM generation
  baseline and its evaluation protocol. Report two gaps separately:
  1. `task-appropriate no-LLM baseline -> single-task PRISM` (cost already
     present at the LLM interface for direct predictors), and
  2. `single-task PRISM -> joint / merged / assembled PRISM` (additional cost
     of sharing).
  This prevents a six-task checkpoint from clearing margins merely because its
  single-task PRISM specialists were weak.
- For **every** primary scientific task—all 3 language-output tasks and all 3
  modality-native scientific-output tasks—predeclare a practically
  acceptable gap to its **same-scale single-task specialist**, so no scientific
  task can be sacrificed to improve another.
- Predeclare a **language-retention margin** relative to the starting base LLM
  checkpoint, since multimodal fine-tuning can induce catastrophic forgetting
  and degrade generalizability even when modality encoders remain frozen
  ([Zhai et al., 2023](#ref-zhai2023)).
- Require **one single checkpoint** to meet **all** six scientific-task margins
  and the base-language margin simultaneously, with uncertainty (three-seed
  confidence intervals). A strong average across tasks cannot hide the
  degradation of any individual scientific capability or language retention, and
  a wide confidence interval is inconclusive rather than evidence of
  equivalence.

**Decision gate for Part 2:**

- If **assembled 2-task frozen connectors** meet every margin, shared LLM
  adaptation was unnecessary for these tasks—a complete, actionable result.
- If **only joint LoRA** (static or adaptive-loss) or **merged shared-LoRA
  specialists** meets every margin, that identifies a concrete regime where
  shared adaptation pays for itself beyond frozen connectors.
- If **none** pass at `32B+` scale, identify the limiting task and pinpoint
  whether its deficit first appeared between the task-appropriate baseline and
  single-task model, within its 2-task modality, or in the full 6-task mixture; that
  specific failure motivates (without presupposing the outcome of) sequential
  acquisition and replay in [Part 2](./omnimodal_sequential_replay_plan.md).

### Scope boundaries and narrow claims

- **Claim scope:** any observed gap is evidence about those **specific
  `(modality, task, dataset)` combinations**, not intrinsic properties of
  "crystal structure vs. DNA."
- **Symmetric multi-task design (6 primary scientific tasks):** every modality
  contributes **both** a language-output task and a complementary
  modality-native task (including generation when that is the modality's core
  capability):
  - **Crystal structure:** crystal structure (optionally paired with text) ->
    text generation/understanding (ALM Core), and text description -> crystal
    structure generation as CIF (ALM Gen) ([Edamadaka et al., 2026](#ref-edamadaka2026)).
  - **Time series:** TS -> language QA and TS -> numerical quantile prediction
    (forecasting and imputation)
    (`SCITS`; [Wu et al., 2025](#ref-wu2025)).
  - **DNA:** DNA -> language QA (`BioReason/KEGG`; [Fallahpour et al., 2025](#ref-fallahpour2025);
    [Kanehisa & Goto, 2000](#ref-kanehisa2000)) and DNA -> scalar expression regression (`Random
    Promoter DREAM Challenge`, bounded nonpathogenic yeast subset; [Rafi et al.,
    2024](#ref-rafi2024)).
  This lets Part 1 separate **within-modality multi-task trade-offs** (text
  output vs. modality-native output) from **cross-modality trade-offs**.
- **Separate tasks vs. paired reasoning:** ALM Core can condition text output
  on a crystal structure, optionally alongside text, while ALM Gen maps a text
  description to a generated crystal structure. Evaluate these routes
  separately; success on either route alone does not establish cross-family
  reasoning with time-series or DNA inputs.
- **Explicit exclusions:** stick to datasets **without reasoning traces** for
  now; synthetic corruption and informative-missingness stress tests are out of
  scope. Crystal-structure generation is an explicit heavy-decoder exception
  for this plan; other native generation, including DNA sequence generation,
  stays in [Part 2](./omnimodal_sequential_replay_plan.md) (P6).

The existing [SCITS study](../../scaling-studies/README.md) mixes text-answer
and numerical output tasks that **both consume time-series inputs**; its text
source is not text-only language pretraining replay. Part 1 generalizes that
dual-task pattern across crystal structures, time series, and DNA while adding
base language retention.

## What exists and what is missing for Part 1

The [main-branch modality status](https://github.com/AI-ModCon/PRISM/tree/main#modality-support-status)
lists text, image, time series, and DNA as supported, but does not establish
joint-training readiness for every combination or provide a crystal-generation
route. ALM supplies a reference implementation for the latter.

| Area | Existing foundation | Missing for Part 1 (P0–P3) |
| --- | --- | --- |
| Sweep | [SCITS launcher](../../applications/timeseries/launch_scits_task_mixture.py), [catalog](../../experiments/LLM_timeseries_scaling.yaml), [weighted presets](../../src/conf/data/scits_task_mixture.yaml) | General modality/task axes, scientific dataset manifests, exposure and compute accounting, adaptive-loss and merge runners. See [Milestone 1 sweep TODOs](#m1-sweep) |
| Input model | [UnifiedTransformer](../../src/model.py) has separate encoders/projectors and an HF language backbone; SCITS already has a lightweight quantile head | A tested common OLMo configuration for crystal-structure + text generation, time series, and DNA. ALM ([Edamadaka et al., 2026](#ref-edamadaka2026)) uses a Qwen3 LLM ([Yang et al., 2025](#ref-yang2025)) and MatterGen diffusion decoder ([Zeni et al., 2025](#ref-zeni2025)); compatibility with the shared OLMo/PRISM training and merging setup is unestablished. Define compatible routes, generation heads/decoders, prompts, metrics, and freeze policies before sweeps. See [Milestone 1 input-model TODOs](#m1-input-model) |
| Training data | [MultiWebDataset](../../src/data/multi_webdataset.py) provides weighted source sampling and distributed shard discovery | Pipeline binds one modality per instance; modality-aware wrapper requires one modality and supports neither DNA nor pure text |
| Other data path | [StreamingMultimodalDataset](../../src/data/multimodal.py) already processes DNA/BioReason and text | Reuse these transforms without duplicating a second DNA implementation; connect to controlled source sampling and manifests |
| Batching | [MultimodalCollator](../../src/data/collate.py) handles common tensor shapes and optional numerical targets | Generic heterogeneous examples are unsafe: ordinary keys come from the first example and are indexed in every example |
| Evaluation | [Per-task validation](../../src/training/validation.py), [SCITS checkpoint evaluator](../../applications/timeseries/eval_task_val_loss.py), and the [KEGG evaluator](../../applications/bioreason/eval_kegg_aurora.py) | No complete six-task checkpoint evaluation matrix; see the [evaluation wiring audit](#part-1-evaluation-wiring-audit) |
| Checkpoints | [Distributed checkpoint code](../../src/training/distributed.py) saves weights, optimizer/scheduler, and data-progress metadata | Tokenizer/source fingerprints, clean LoRA/specialist export for merging, and validated FSDP checkpoint evaluation at 7B and 32B+ |

### <a id="m1-scope"></a>Milestone 1 accounting: 1B six-task joint training (Sweep and Input model)

**Milestone 1** targets one static-mixture joint run on the OLMo-1B July 2024
checkpoint (`allenai/OLMo-1B-0724-hf`): ALM Core, ALM Edit, SCITS QA, SCITS
forecast, KEGG DNA QA, and DREAM regression, with optional text-only Tulu 3
co-training. ALM Gen is **outside M1**; broader Part 1 references to text-only
crystal generation describe later work. Train ALM Stage 1 alignment
(structure → description) and Stage 2 instruction buckets **together**, not
as a sequential projector warm start. ALM Edit uses its producer-consumer
bridge, timestep fusion, and CSP MatterGen path. The balance between the joint
Stage 1/2 sources and Edit remains to be chosen, not inferred from upstream
Stage 3 bucket weights.

Use ChatML only for the applicable ALM instruction examples: supervise assistant
response tokens and the assistant end marker, not headers or other turns. This
does **not** prescribe ChatML or the same loss mask for Tulu 3 or other sources.
Items that only matter for later P3 comparisons (adaptive-loss, merging,
7B/32B+) remain deferred.

**M1 P0 decisions (locked):**

1. **DNA encoder:** NT-2.5B (`d_dna: 2560`); assert no random frozen adapter is
   created.
2. **New-token embeddings:** stick with PRISM's existing seeded (`manual_seed(0)`),
   grow-only `resize_token_embeddings` convention. Train atom-readout and ChatML
   rows; freeze modality placeholder rows and base vocabulary rows.
3. **M1 freeze / trainable policy:** keep pretrained encoders (OrbV3, NT-2.5B,
   TS encoder), the OLMo-1B backbone, and pretrained decoder backbones (CSP
   MatterGen backbone) frozen. Always train projectors, atom-readout and ChatML embeddings,
   unpretrained/newly initialized decoder heads and adapters (TS forecasting
   head, DNA expression head, ALM Edit producer-consumer bridge and
   conditioning adapters). Support both maximal-frozen (no LoRA) and LoRA
   regimes; follow BioReason SFT LoRA conventions (`lora_r: 32`,
   `lora_alpha: 64`, `lora_dropout: 0.05`, `lora_target_modules: null` = all
   eligible `nn.Linear` except `lm_head`, with GRPO-style explicit target lists
   supported). Leave unfreezing pretrained encoders, decoders, or backbone
   weights for post-M1.
4. **ALM Edit bridge initialization:** start with IPA Mode C; flag bridge and
   IPA scale initialization for further empirical study.
5. **Hierarchical one-shot mixture:** single-stage joint training across
   high-level modalities (`text`, `time_series`, `crystal`, `dna`), with
   within-modality mixing underneath. ALM Core and ALM Edit are separate
   high-level tasks, alongside tasks such as SciTS QA and forecasting, and are
   trained simultaneously. Within Core, use weights `0.40,0.40,0.14,0.04,0.02`
   for `describe,property_apps,arxiv,camel,mascqa`. Within Edit, use weights
   `0.08,0.15,0.08,0.04,0.40,0.15,0.10` for
   `describe,csp,ood,app,atomtxt,polymorph,doping`. These are conditional
   weights within each task, not Core-versus-Edit or overall task weights.
6. **ALM data hygiene:** run a light dedup sweep (avoiding `describe` /
   `property_apps` double counting), keep reasoning traces (do not filter them
   out), skip Edit targets that fail the geometry filter, and design/document
   train/eval splits cleanly.
7. **Tulu 3 (`text_lm`):** include in the high-level modality mixture at a
   small share (5–10%), with assistant-only SFT loss (ignoring system/user
   turns) and documented train/eval splits.

**M1 data and validation status.**

- [x] Staged and validated the five understanding and seven generation source
  buckets under `/flare/ModCon/pemami/data/webdataset/alm-complete`; these are
  source-record shards, **not training-ready examples**.
- [ ] Build filtered, formatted Stage 1/2 examples and join them with cached
  Orb features. Light dedup and split audit completed (see
  [docs/api/encoders.md](../api/encoders.md)): `describe` and `property_apps`
  are byte-identical source views (use one canonical copy for both task
  formatters); `camel`/`arxiv`/`mascqa` have zero
  train/val overlap (17/334/0 train dups); GPT-Narratives `unspecified` holds
  out 500 rows per source (2,000 eval); **all 500 Edit `eval` rows per bucket
  appear in `train` by `row_id` and must be excluded from `train`**, plus a
  held-out 500-target eval split for `csp`/`describe` (which share 100% of
  target structures with `ood`). Keep reasoning traces.
- [x] Add a single-record Stage 1 LLM4Mat structure-description formatter
  with assistant-only labels and an explicit merged-length check. It is not
  yet connected to a sampler or trainer.
- [x] Add a single-record LLM4Mat numeric-property formatter with
  assistant-only labels. Dataset-specific property selection, filtering, and
  training integration remain open.
- [x] Add single-record CAMEL and arXiv ALM text-task formatters; filtering
  and training integration remain open and Tulu 3 remains separate.
- [ ] Prepare ALM Edit inputs and diffusion targets from the seven staged
  buckets. The upstream Stage 3 ordering `describe,csp,ood,app,atomtxt,polymorph,doping`
  uses weights `0.08,0.15,0.08,0.04,0.40,0.15,0.10`; these are within-Edit
  weights, not the overall Stage 1/2/Edit mixture.
  A prompt-only formatter, post-splice atom-readout test, target-structure
  converter with upstream's geometry filter, and a partitioned
  `ALMEditDataset` for mixed input/no-input buckets are in place. Verified Orb
  caches now cover every `atomtxt`, `polymorph`, and `doping` input (one
  overlapping-atom input excluded), and one record per bucket type passed the
  OLMo-to-CSP backward smoke on XPU. The bucket sampler and a production
  Edit decoder backend remain.
- [x] Add [Tulu 3 SFT](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)
  as `text_lm` in the high-level modality mixture (5–10% initial share):
  staged and fingerprinted under `/flare/ModCon/pemami/data/tulu-3-sft-mixture`
  (6 parquet shards, 939,343 rows; deterministic 1% eval split = 929,870 train
  / 9,473 eval in `manifest.json`), with assistant-only SFT formatter
  (`src/data/tulu3.py`, Tulu/OLMo native turn headers + EOS, validated on 100
  real staged records: 96 encoded under 2048 tokens, 4 overlength).
- Sequence-length exclusions for the current 1B tokenizer and 4,096-token
  limit are documented in the
  [training length audit](../../experiments/omnimodal_length_audit.md).
  SciTS QA/forecast examples are skipped without truncating their text when
  their text plus the configured time-series token reservation exceeds the
  merged limit. The current 249-token reservation excludes 283 forecast rows
  with text above 4,096 tokens and another 28 whose text fits but merged
  sequence does not. ALM Core and Tulu already skip overlength examples;
  ALM Edit now skips overlength text prompts when used in the joint loader.
  The exclusions depend on tokenizer, encoder reservation, and dataset
  fingerprints; regenerate the audit if those change.
- [ ] Verify source-specific masks, sampling, split hygiene, checkpoint
  provenance, and real one-node forward/backward before claiming joint-training
  readiness.

Status updated through commit `3367f00` on `omnimodal-forgetting-plan`
(branched from `main` at `2fe0ca5`) and `origin/bioreason-multimodal-7b`. ALM upstream:
[`learningmatter-mit/alm`](https://github.com/learningmatter-mit/alm).

#### <a id="m1-sweep"></a>Sweep

**Accounting.**

| Component | Status | Evidence / gap |
| --- | --- | --- |
| Launcher CLI, dry-run, Aurora submission | Partial (SCITS-only) | [launch_scits_task_mixture.py](../../applications/timeseries/launch_scits_task_mixture.py) supports `backbone∈{qwen,olmo}`, `regime∈{PROJECTOR,ENCODER,BACKBONE}`, text share `0–100`, seeds, and print/dry-run/submit. It delegates to `tools/launch_aurora_web.py`. Sources (text vs. numerical SCITS), dataset config, and validation shards are hardcoded. There is no LoRA regime axis |
| Experiment catalog + lookup | Ready (schema), absent (content) | `experiments/*.yaml` share an `experiments:` list (common overrides + variants), looked up by `lookup_experiment` in `tools/_launch_common.py`. [stage_a_round1_olmo3_1b.yaml](../../experiments/stage_a_round1_olmo3_1b.yaml) adds per-cell budget/FLOP fields. No Part 1 catalog exists |
| Weighted source presets | Partial | [scits_task_mixture.yaml](../../src/conf/data/scits_task_mixture.yaml) defines groups + presets for two SCITS sources. [MultiWebDataset](../../src/data/multi_webdataset.py) samples **per example** with `Random(seed + epoch)`, not per `(modality, task)` step |
| Exposure / compute accounting | Partial | `src/utils/perf_log.py` logs throughput, tokens/samples, and optional calibrated FLOPs. No per-source realized exposure (samples, supervised tokens, modality tokens, numeric targets) or device-hours |
| Run provenance | Partial | Checkpoints save data-progress metadata. No tokenizer/source/asset fingerprints in a run manifest |
| Adaptive-loss runner | Absent | No per-task loss balancing anywhere in `src/`, `applications/`, `tools/` |
| Merge runner | Absent | `origin/bioreason-multimodal-7b:applications/bioreason/helpers/merge_checkpoints.py` is a safetensors **overlay** (overlay wins on name clash), not task arithmetic/TIES/DARE |
| Tests | Partial | `tests/test_scits_task_mixture.py` covers only the SCITS launcher |

**TODO for Milestone 1.**

- [x] **S1. Part 1 catalog** `experiments/omnimodal_training.yaml` (same schema as the
  SCITS catalog). Include: source IDs `alm_core`, `alm_edit`, `scits_qa`,
  `scits_forecast`, `kegg_qa`, `dream_expr`, `text_lm` (optional Tulu 3); pinned OLMo-1B revision; freeze
  regime; seeds; step/sample budget; and per-source dataset roots via `PRISM_*`
  site variables. Leave `LLM_timeseries_scaling.yaml` untouched.
- [x] **S2. Mixture presets** `src/conf/data/omnimodal_mixture.yaml`: six single-source
  endpoints, uniform 6-task joint, and 6-task + Tulu 3 `text_lm` (5–10% high-level
  share). Weights are **hierarchical source-step probabilities** (high-level
  modality weights across `text`, `time_series`, `crystal`, `dna`, with
  within-modality task/bucket weights underneath, e.g. ALM Edit's within-Edit
  weights), consumed by the P1 homogeneous-microbatch sampler rather than
  per-example weights.
- [x] **S3. Generic launcher** `applications/omnimodal/launch_omnimodal.py` (uses
  `lookup_experiment` from `tools/_launch_common.py`, keeping the SCITS launcher
  and `LLM_timeseries_scaling.yaml` untouched). Axes: preset, regime
  (`maximal_frozen`, `lora`, `smoke`), seed, and scale (`1b` only).
  `--dry-run` prints the full Hydra override list.
- [x] **S4. Preflight (P0 gate)**, runnable on a login node without accelerators
  (`applications/omnimodal/launch_omnimodal.py --preflight`). Validates the
  hierarchical mixture preset (rejecting missing/unnormalized weights rather
  than renormalizing), computes the extended tokenizer SHA-256 fingerprint,
  and checks staged assets (validated live against the staged OLMo-1B snapshot
  and CSP checkpoint).
- [x] **S5. Exposure + compute accounting** (`src/utils/exposure.py`):
  `ExposureTracker` records per-source optimizer steps, samples, supervised
  text tokens, modality tokens, numeric target elements, crystals generated,
  and MatterGen denoiser passes, alongside online device-hours, LLM +
  MatterGen FLOPs, and separate offline OrbV3 cache cost, appending to
  `perf.jsonl` and updating the run manifest.
- [x] **S6. Run manifest**: `--write-manifest` records git SHA, catalog/variant
  ID, preset + resolved/expanded hierarchical weights, resolved Hydra overrides,
  tokenizer SHA-256 fingerprint, and preflight status.
- [x] **S7. Tests**: launcher dry-run snapshots, preflight pass/fail, run
  manifest, and hierarchical preset weight/frequency validation
  (`tests/test_omnimodal_launcher.py`, `tests/test_omnimodal_config.py`).
- [x] **S8. Aurora job template** (`applications/omnimodal/submit_omnimodal_aurora.sh`)
  for a 1-node 1B joint smoke and full run (6 XPU devices per node, no expired
  reservation defaults, offline preflight + run manifest, `DRY_RUN=1` verified
  on the login node). The launcher maps PALS/Intel MPI ranks for Accelerate,
  uses the pre-oneAPI MPI launcher, and defaults oneCCL to the framework's
  TCP OFI provider on this single node. Override with `PRISM_MPIEXEC` or
  `PRISM_FI_PROVIDER` as needed; `MPI_CPU_DEPTH` controls PALS CPU binding.
  `WANDB_MODE` is also passed into the Hydra configuration.

#### KEGG evaluation integration (2026-12-29)

`ZoneATrainer.run_kegg_eval` now uses the Aurora evaluator in
[`applications/bioreason/eval_kegg_aurora.py`](../../applications/bioreason/eval_kegg_aurora.py),
not the absent root-level `eval_kegg` module. Omnimodal evaluation shares
`KeggQADataset`'s user prompt and DNA tokenization with training; the
standalone evaluator selects that path when `data.mixture_preset` is set.
BioReason's existing prompt and forced-answer scoring protocol are preserved.
Metrics include exact-match accuracy, macro/weighted F1, natural accuracy
(missing answer tags count as incorrect), natural answer-tag rate, and
forced-answer rate. The majority-label baseline is explicitly an
evaluation-label reference, not a train-derived baseline. Generation failures
propagate rather than silently removing examples from the denominator.

Periodic evaluation requires `training.eval_enabled=true` and a nonzero
`training.eval_every_n_steps`. It runs when the joint loader includes `kegg_qa`.
Set `PRISM_KEGG_EVAL_ROOT` to a separately staged validation Dataset
(`datasets.save_to_disk`), or supply a local DatasetDict containing `val`
through `PRISM_KEGG_ROOT`. A training-only Dataset is not a fallback.
`training.kegg_eval_max_examples` limits records and
`training.kegg_eval_max_new_tokens` defaults to 1024.

Job `9283863` on `x4310c6s5b0n0` verified three optimizer steps on six XPUs
with periodic generation/metrics on one real validation record, followed by
standalone loading/evaluation of that run's `step_final` checkpoint.
The eight-token generation cap was deliberately smoke-only; accuracy and
full-split evaluation remain unqualified. Logs and standalone JSON are under
`/flare/ModCon/pemami/outputs/kegg-eval-9283863/`.

The staged 1,159-row training and 144-row validation Arrow files have SHA-256
`f01abb24f407dc820ec7fdc6d0e01762551869ab0213e2458c7d91da019c28e4`
and `dbe62c7f56f4ffcd7e9690612845a2439d7b4a902bc2f6e4704033d1bc880669`,
respectively. Exact comparison found 121 validation rows with a training
reference sequence, 92 with a training variant sequence, 92 with a training
reference/variant pair, and 144 with a training question. No validation row
matched a training row on the combination of both sequences and question.
These checks do not establish locus or homology independence. The normalized
training-majority answer is `alzheimers disease` (176/1,159 training rows;
22/144 validation rows).

After correcting interleaved generation and continuation decoding, job
`9285330` loaded the three-step checkpoint and evaluated two validation rows
with a 16-token generation cap. Both answers were forced and empty. The
per-record output is
`/flare/ModCon/pemami/outputs/kegg-eval-postfix-9285330/smoke.json`;
this confirms execution only, not full-split accuracy.

Standalone omnimodal evaluation example:

```bash
python applications/bioreason/eval_kegg_aurora.py \
  --ckpt "$CHECKPOINT" --data "$KEGG_VALIDATION" --output "$RESULTS" \
  model=prism_olmo_1b_omnimodal \
  data.mixture_preset=single_kegg_qa data.kegg_root="$KEGG_VALIDATION"
```

**Deferred past M1:** single-task / 2-task / pairwise-fraction grids, adaptive-loss
runner (same fixed source schedule), LoRA merge runner (task arithmetic, TIES,
DARE, linear), 7B/32B+ scale axes, three-seed confirmatory sweeps.

#### <a id="m1-input-model"></a>Input model

**Accounting by route (HEAD unless stated).**

| Route | Encoder → projector | Output head / loss | Status |
| --- | --- | --- | --- |
| Text LM / retention | Backbone embeddings | `LMHeadDecoder` shifted CE ([src/decoders/lm_head.py](../../src/decoders/lm_head.py)) | Head exists; optional Tulu 3 joint-data integration and objective remain open |
| SCITS TS → QA | TS encoder + `ModalityProjector` ([preset](../../src/conf/model/prism_olmo1b_timeomni_ts.yaml)) | Text CE | Ready at 1B |
| SCITS TS → quantile forecast | Same | `TimeSeriesDecoder` quantile head; forecast rows mask text labels ([src/model.py](../../src/model.py) `output_decoders`) | Ready at 1B |
| KEGG DNA → QA | `DNAEncoder` (NT) + projector, interleaved `<dna_*>` markers ([prism_olmo_1b.yaml](../../src/conf/model/prism_olmo_1b.yaml)) | Text CE | Ready, **with a bug**: the preset sets `d_dna: 768`, but the default `dna_model_name` is NT-2.5B (hidden 2560). That inserts a random `Linear(2560→768)` that stays frozen with the encoder (fixed for 7B on the bioreason branch by setting `d_dna: 2560`) |
| DREAM DNA → expression | Same DNA path | `RegressionDecoder` class exists ([src/decoders/regression.py](../../src/decoders/regression.py)), but `UnifiedTransformer` reserves the `"regression"` decoder name for the VLA `action_head` and skips it | Partial |
| ALM Core: crystal (+text) → text | Cached per-atom OrbV3 input, projector, and variable-length splice ([src/encoders/orb.py](../../src/encoders/orb.py)) | Text CE and explicit per-token masks | Partial: real pretrained features tested on CPU; cache/data integration and real-backbone training remain |
| ALM Edit: crystal (+text) → crystal | Cached input crystal for Edit buckets with structures; post-splice atom/context readout | MatterGen XPU feasibility prototype; no integrated producer-consumer backend | Partial feasibility only; checkpoint-backed training and generation remain |
| Mixed-modality batches | — | Absent modalities are permitted when their markers are absent | Implemented for interleaving; full source routing and mixed-data integration remain |
| LoRA | `apply_lora_torchtune` ([src/utils/lora_utils.py](../../src/utils/lora_utils.py)); ZoneA/ZoneD export adapters | Configured targets and Hydra sidecar handling | Implemented with stub tests; real torchtune/1B integration remains unverified |

**What ALM provides vs. what transfers to OLMo-1B.** ALM ([upstream](https://github.com/learningmatter-mit/alm), Qwen3-8B, CUDA-12, py3.10, `transformers<5`) uses:

- **Encoder:** frozen OrbV3 (`orb_v3_direct_20_omat`, 256-d per atom) → trainable
  `Linear-GELU-Linear` projector → per-atom soft tokens spliced at a single
  `<atoms>` placeholder (variable length, `max_atoms` cap). It supports **cached
  per-atom embeddings**, so OrbV3 is not needed in the training loop.
- **Decoder:** `K=8` added output tokens `[atoms_0..7]`. For M1 ALM Edit,
  select 128 merged context states plus the eight output-token states after
  splicing, and feed the producer-consumer bridge with timestep fusion into
  CSP MatterGen. Diffusion loss must back-propagate live through the bridge
  into the LLM. ALM Gen's consumer-only path is not the M1 default
  ([STEERING.md](https://github.com/learningmatter-mit/alm/blob/main/STEERING.md)).

Only **OrbV3** and the **MatterGen base checkpoint** transfer to OLMo-1B. The
released ALM projector, LoRA, and bridge weights are sized for Qwen3-8B
(`d=4096`) and must be retrained at `d=2048`.

**TODO for Milestone 1.**

- *A. Port fixes from `origin/bioreason-multimodal-7b`* without the
  protein/GO-graph modalities.
  - [x] A1. `src/model.py`: raise on missing modality embeddings only when that
    modality's markers are present. Required for homogeneous per-source batches.
  - [x] A2. `src/model.py`: cast encoder features to projector dtype before
    projection (frozen fp32 encoders feeding bf16 projectors).
  - [x] A3. LoRA: honor `lora_target_modules`, coerce the Hydra list, and fix the
    sidecar crash. `tests/test_lora_target_modules.py` covers target selection
    and sidecar behavior with a stub; real torchtune integration remains to be
    validated.
  - [x] A4. `projector_overrides` and Zone A `frozen_projectors` implemented.
    `freeze_connector` still freezes all projectors. Selective freezing is
    explicitly rejected on native DDP/FSDP, GRPO, and VLA paths.
  - [ ] A4 follow-up: support selective freezing on any of those trainer paths
    required by the chosen M1 regime. `trainable_encoders` and
    `fp32_trainable_weights` remain optional.
- *B. Common 1B preset* `src/conf/model/prism_olmo_1b_omnimodal.yaml`.
  - [x] B1. Pinned `allenai/OLMo-1B-0724-hf` revision.
    `modalities: [text, dna, time_series, crystal]`.
    `output_decoders: [text, time_series, dna_expression]` (`crystal` to be
    added once E5 `CrystalDecoder` lands).
    TS encoder settings copied from `prism_olmo1b_intern_s2_397b_ts_forecast.yaml`
    (`intern_s2_397b`, `d_ts: 4096`, `ts_variates: 10`, `max_ts_length: 512`).
  - [x] B2. Fix the DNA width: use NT-2.5B with `d_dna: 2560`. Assert no random
    frozen adapter is created.
  - [x] B3. Keep OLMo-1B projector norm settings (`l2_token`, `target_norm: 0.25`,
    embed scale `0.0055`) and apply them to the crystal projector via
    `projector_overrides`.
- *C. Tokenizer* `tokenizers/prism-olmo-1b-omnimodal` (extends `prism-olmo-1b-interleaved`).
  - [x] C1. Add crystal input markers (`<crystal_start>`, `<crystal_end>`) and the
    eight `[atoms_i]` output tokens. Verify every existing token ID is unchanged.
    Record the tokenizer fingerprint. ChatML delimiter special tokens were also added.
  - [x] C2. Stick with PRISM's seeded (`manual_seed(0)`), grow-only
    `resize_token_embeddings` initialization. Train atom-readout and ChatML
    rows in both regimes; freeze time-series, crystal, and DNA placeholder
    rows. The omnimodal preset masks their text-output logits in training and
    generation and rejects supervised placeholder targets. Set
    `mask_modality_output_logits: false` and revise the trainable rows for a
    future task that predicts them.
    This changes text-loss normalization relative to earlier runs.
    Zone A clears placeholder optimizer moments on full resume. Native optimizer
    groups have changed, so older native optimizer checkpoints require a
    weights-only restart; sharded embedding groups are not supported.
  - [x] C3. Implement ChatML formatting and explicit assistant-only labels,
    including the assistant end marker; preserve labels through collation and
    interleaving. Generation must explicitly stop on `<|im_end|>`.
  - [x] C4. Connect that formatter only to applicable ALM dataset examples and
    validate loss masks using the real backbone and staged data. On Aurora job
    `9246207`, staged `describe`, `property` (`Ef_per_atom`), `camel`, and
    `arxiv` records all passed assistant-only ChatML loss-mask and backward
    checks with pretrained OLMo-1B and real OrbV3 caches (`<|im_end|>`
    supervised with nonzero gradient, base vocabulary zero-grad, crystal
    projector gradients on CIF routes only).
- *D. Crystal encoder (ALM Core input).*
  - [x] D1. Add a `Modality.CRYSTAL` distinct from generic `graph`, plus a dummy
    batch and marker contract.
  - [x] D2. `CachedOrbV3Encoder` batches frozen cached per-atom 256-d features,
    caps atom counts, and splices only valid atoms per example. CPU tests cover
    variable lengths, empty rows, masks, labels, and projector gradients.
    Live Orb inference inside the training model is not implemented.
  - [x] D3a. Add the offline
    [OrbV3 shard cache writer](../../applications/material_science/cache_orbv3_shard.py):
    source-shard hash plus sample key identifies each input; the manifest
    fingerprints checkpoint, encoder version, and output. Real pretrained
    CPU features on three staged Edit structures matched direct inference
    within `rtol=2e-5, atol=2e-5`.
  - [x] D3b. Validate the cache writer on Aurora XPU using 24 staged Edit,
    CIF, and narrative structures: CPU neighbor graph construction plus XPU
    inference matched CPU features within `rtol=2e-4, atol=2e-4` on job `9234805`.
  - [x] D3c. Add a shard-level reader that checks source/cache provenance,
    matches sample keys, and yields per-atom tensors. Test real Orb features
    through the reader and crystal splice on XPU with a tiny text encoder.
  - [ ] D3d. Generate and validate the required full caches and connect them
    to the training dataset. An explicit finite LLM4Mat source/cache dataset
    now formats and partitions whole shards across ranks and workers; a
    one-record subset passed real OLMo/Orb XPU backward. Filtering, equal
    distributed step counts, trainer integration, full caches and performance
    validation remain open.
  - [x] D4. Add a trainable `ModalityProjector(256 → d_model)` and per-token
    normalization overrides. `CrystalGraphTokenEncoder` remains a separate
    ablation; the 2048-wide M1 preset is still pending.
  - [ ] D5. Integrate ALM alignment and instruction examples in the **same**
    joint source mixture, with a declared budget and source weights. The
    builder now samples all five Core buckets at the weights above, alongside
    the separate Edit task. All 146 GPT-Narratives Orb shards passed reader
    integrity verification: 1,453,485 records cached and 8 excluded for
    nonfinite Orb features. On Aurora,
    100 examples from each Core bucket loaded, and one example per bucket
    passed pretrained OLMo-1B XPU forward/backward with finite loss and
    gradients. Two-XPU DDP also completed one optimizer step each for Core
    description and property prediction. In a separate sequential two-rank
    loader smoke, all Core and Edit buckets loaded on both ranks and 32 joint
    source draws matched. Distributed joint training and evaluation split
    isolation remain to be validated; narrative holdouts alone do not rule out
    structure overlap with other sources.
- *E. Crystal decoder (ALM Edit output).* ALM Gen remains outside M1.
  - [x] E1. Complete the MatterGen XPU feasibility spike: 22 operation tests
    passed, and a random full-width CSP model propagated a gradient to synthetic
    conditioning. See the [prototype results](../../applications/material_science/mattergen_xpu/README.md).
  - [ ] E1 follow-up. The released CSP backbone now passes a one-example
    CPU/XPU loss and synthetic-conditioning gradient comparison. Its
    newly initialized bridge is not the released trained bridge. A
    single-record OLMo-to-CSP backward smoke passed for doping, atomtxt,
    polymorph, and csp records (at most 3.5 GB peak). An earlier CPU/XPU
    parity failure came from near-ties under a non-checkpoint 12-neighbor cap.
    With the checkpoint's 50/5 graph limits, four seeds matched on job `9234917`.
    On job `9246207`, the batched XPU projector-gradient failure was traced to
    `torch.nn.utils.rnn.pad_sequence` dispatching to `WarnNotImplemented` under
    IPEX and fixed in `src/decoders/conditioning.py` (`F.pad` + `torch.stack`);
    the 4-row mixed Edit smoke passed (`loss=0.504`, `proj_grad=9.7e-5`,
    `4.81 GB` peak), and production `MatterGenBackend` + `CrystalDecoder` +
    ported `AtomsMapperProducerConsumer` passed with frozen CSP backbone and
    row-masked new-token embeddings (`base_emb_grad=0`, `new_emb_grad=2.25e-4`).
    On the same job, `MatterGenBackend.generate(..., num_samples=2)` produced
    valid CIFs on XPU, 2-rank XPU DDP (`xccl`) passed switching between
    `text_lm` and `alm_edit` within one grad-accum step (`4.89 GB` peak), and
    a single real OLMo-1B model passed sequential `text_lm`, `scits_forecast`,
    `dream_expr`, and `alm_edit` forward/backward (`4.69 GB` peak). Empirical
    Mode C init scaling and real `torchtune` LoRA on OLMo-1B remain.
  - [x] E2. Readout: add `positions: token_ids` to `build_readout`. It selects the
    final hidden states at the `[atoms_i]` IDs **after** modality splicing,
    validates each requested ID, and supports the 128-context-plus-8-atom
    selection used by ALM Edit. Tests cover gradients and post-splice positions.
  - [ ] E3. Port the ALM Edit producer-consumer bridge and timestep fusion into
    the production connector/backend path, with 2048-wide LLM input and the
    appropriate MatterGen dimensions. `AtomsMapperProducerConsumer` is now
    ported into `src/connectors/alm_bridge.py` with configurable
    `out_proj_init_std`, wired into `MatterGenBackend`, and CPU-tested for
    shapes and zero vs. nonzero gradient flow. Real MatterGen timestep-fusion
    and empirical IPA Mode C / scale study remain on XPU.
  - [x] E4. Backend: `src/decoders/mattergen_backend.py` with the `OmniGen2Backend`
    contract:
    - lazy load, `preflight`, `provenance`, `checkpoint_manifest`;
    - `training_step` (sets `chemgraph["alm_embedding"]` live, no detach);
    - `generate` for the Edit/CSP path (`num_samples` → CIF; predictor/corrector
      sampling loop on real MatterGen remains to be validated on XPU).

    Enforces frozen pretrained CSP backbone with trainable bridge/adapters
    (`configure_training(train_diffusion=False)`) and pins `IPA_INIT_MODE` /
    `IPA_C_SCALE` in provenance/manifest.
  - [x] E5. `CrystalDecoder(OutputDecoder)` registered as `"crystal"` in
    `self.decoders` and `src/conf/model/prism_olmo_1b_omnimodal.yaml`. Targets
    are MatterGen `ChemGraph`s built from Edit targets. Diffusion loss only.
- *F. DREAM expression head.*
  - [x] F1. Register a `dna_expression` decoder (`RegressionDecoder`, `output_dim=1`)
    without colliding with the VLA `"regression"` name. Use a declared pooled
    readout (mean over DNA span, or last valid token), train-split target
    standardization, and MSE loss. Report Pearson *r* / MSE.
- *G. Task-routed loss dispatch.*
  - [x] G1. Pass the batch's source/task ID into `UnifiedTransformer.forward` so only
    that task's decoders compute loss. Generalize the forecast-row text-label
    masking to regression and crystal-Edit batches. ALM Edit keeps the prompt
    unsupervised and supervises the diffusion target.
    Text-only batches must work without any modality features.
- *H. Freeze policy for the M1 run.*
  - [x] H1. Implement and test the locked M1 trainable groups and freeze
    regimes: pretrained encoders (OrbV3, NT-2.5B, TS), OLMo-1B backbone, and
    pretrained CSP MatterGen backbone stay frozen; projectors, atom/ChatML
    embedding rows, unpretrained decoder heads (TS forecasting, DNA expression),
    and the ALM Edit bridge/conditioning adapters train. Support both the
    maximal-frozen regime and LoRA (BioReason SFT convention: `lora_r=32`,
    `lora_alpha=64`, `lora_dropout=0.05`, `lora_target_modules=null` = all
    eligible `nn.Linear` except `lm_head`; re-enable atom/ChatML embedding rows
    after `apply_lora_torchtune`). Leave updating pretrained encoders,
    decoders, or backbone weights for post-M1.
  - [x] H2. Resolve freezing once, before wrapping and optimizer construction.
    Re-assert it after tokenizer resize, LoRA application, and resume, and log
    exact parameter groups.
- *I. Tests (CPU, tiny backbone).*
  - [x] I1a. CPU tests for variable-atom crystal splicing and `[atoms_i]`
    readout positions after the splice.
  - [x] I1b. MatterGen backend contract with a stubbed diffusion module,
    `CrystalDecoder` live gradient flow, and DREAM `dna_expression` head loss
    (real MatterGen bridge init study on XPU remains under E1 follow-up).
  - [x] I2. Homogeneous batches of all seven routes in sequence (no
    missing-embedding error, exact `last_loss_components` dispatch in
    `tests/test_joint_omnimodal_loader.py`), and frozen-LLM text logits
    unchanged when only projectors train (`tests/test_omnimodal_freeze_policy.py`).
- *J. Gate.*
  - [x] J1. On one Aurora compute node (job `9246450`, `x4500c7s6b0n0`), ran one
    real forward/backward per route across all 7 routes (`text_lm` Tulu 3,
    `alm_core`, `alm_edit`, `scits_qa`, `scits_forecast`, `kegg_qa`,
    `dream_expr`) with the full 3.92B-param 1B omnimodal preset (real OLMo-1B +
    NT-2.5B + TimeOmni TS + CachedOrbV3 + MatterGen CSP) in `maximal_frozen`.
    All 7 losses finite, zero gradient leaks to frozen params or base vocab
    rows, peak memory `13.1–14.0 GB` (crystal-Edit `13.12 GB`). LoRA regime
    check on XPU awaits `torchtune` in the MatterGen/PyG venv.

**Deferred past M1:** live OrbV3 inside the training model, ALM Gen,
T2C-FK steered sampling, unfreezing pretrained encoders/decoders/backbone
weights (full-model fine-tuning as a comparative sweep regime),
OLMo-3 7B and 32B+ presets, and task-routed duplicate projectors for the merge
baseline.

## Experimental controls

### Freeze regimes

| Regime | Trainable | Frozen | Role in Part 1 |
| --- | --- | --- | --- |
| Direct encoder-to-head (no LLM) | Lightweight task head only (optional encoder ablation) | Pretrained modality encoder (no LLM) | Specialist qualification for numerical tasks; crystal generation needs a matched non-LLM generator baseline, defined at P0 |
| Maximally frozen (independent connectors) | Acquired input projectors; randomly initialized output heads | LLM, pretrained modality encoders | **Competitive baseline** (assembled 2-task per-modality connectors around frozen LLM; cf. [Li et al., 2023](#ref-li2023); [Golkar et al., 2026](#ref-golkar2026)) + disjoint-route assembly sanity check |
| LoRA-adapted LLM | Shared LLM LoRA adapters ([Hu et al., 2021](#ref-hu2021); base LLM weights, embeddings, and LM head frozen); acquired input projectors; randomly initialized output heads | Base LLM weights, embeddings, LM head, pretrained modality encoders (separately ablatable) | **Primary nontrivial shared-backbone and merging regime** across 1B, 7B, and 32B+ |
| Fully unfrozen | LLM, acquired encoders, projectors, random heads | None on acquired input paths | Upper-bound plasticity and full-weight interference comparison (at tractable scales) |
| Optional diagnostic | Encoders + projectors + random heads, or LLM + projectors with frozen encoders | Explicit complement of chosen components | Isolates encoder vs. LLM interference where needed |

Audit any random projection internal to an encoder (including DNA's
dimension-adjustment layer): align dimensions or classify it as a trainable
adapter rather than accidentally freezing a random bottleneck. Use
`model.freeze_backbone` / `model.freeze_encoders` and matching training freeze
fields consistently, resolve once before distributed wrapping and optimizer
construction, record exact parameter groups, and re-assert after tokenizer
resizing and resume. Keep frozen pretrained components in eval mode while
preserving gradients through the frozen LLM to trainable projectors/adapters.

**Crucial negative control:** with unchanged vocabulary, prompts, and routing,
frozen-LLM text-only predictions must not change when only non-text projectors
are trained. Text replay has no trainable path in that baseline; do not call
backward on a detached loss or report zero-gradient text loss as a learning
benefit.

### Making frozen connectors, merging, and adaptive-loss baselines nontrivial and fair

- **Frozen connectors as both sanity check and competitive baseline:**
  - *Implementation sanity check:* assembling independently trained disjoint
    frozen routes around an unchanged frozen LLM must reproduce each specialist
    under identical routing. Do not claim this as evidence that conflicting
    updates can be merged.
  - *Competitive frozen-connector baseline (AIMM-inspired; [Golkar et al., 2026](#ref-golkar2026)):*
    separately train **one connector per modality on both of its tasks**
    (language + structured/numerical) with the LLM frozen, then assemble all
    three modality connectors around the unchanged frozen LLM and evaluate all
    6 tasks plus base language. This borrows AIMM's core frozen-backbone design
    principle without claiming to reproduce its layer-injection protocol.
- **Equal task-routing information across methods:** give competing methods the
  same routing information. If a 6-specialist merge retains **two** projectors
  per modality and selects by task ID, label it explicitly as **task-routed**
  rather than comparing it silently against a joint model with only one
  projector per modality.
- **Primary merge comparison (shared LoRA):** train single-task specialists
  (for each of the 6 `(modality, task)` pairs) and single-modality 2-task
  specialists (1 projector per modality) from the exact same base checkpoint,
  retain modality-specific modules and task heads under matched routing, merge
  their updates to the shared LLM (e.g., task-arithmetic, [Ilharco et al., 2022](#ref-ilharco2022);
  TIES, [Yadav et al., 2023](#ref-yadav2023); DARE, [Yu et al., 2023](#ref-yu2023);
  or linear LoRA merging), and compare directly against joint LoRA training and
  assembled frozen connectors.
- **Fixed source schedule for adaptive loss:** hold the exact source-sampling
  schedule fixed between static joint training and adaptive-loss joint training
  (e.g., M2-Omni-style dynamic modality balancing, [Guo et al., 2025](#ref-guo2025);
  or AMD-style adaptive mutual distillation, [Li et al., 2026](#ref-li2026)) so
  that loss balancing is the **only** variable changed.
- **Honest cost accounting:** count **all** specialist training and merge
  hyperparameter/coefficient tuning toward the merge budget. Report
  **exposure-matched** comparisons (equal per-task examples/tokens) and
  **compute-matched** comparisons (equal total device-hours/FLOPs) separately.

### Base LLM scale control (`1B -> 7B -> 32B+`)

Base LLM capacity is a major confounder: poor interference at 1B and 7B does not
establish that a 32B+ backbone fails similarly. Move one decisive scale
comparison directly into P3 rather than deferring it:

- Start integration and full mixture sweeps on the sweep's OLMo-1B July 2024
  checkpoint ([Groeneveld et al., 2024](#ref-groeneveld2024)).
- Repeat a preselected **direct no-LLM predictor vs. single-task specialist vs.
  assembled 2-task frozen connectors vs. static-joint vs. adaptive-joint vs.
  merged-specialist** comparison at **7B** (OLMo-3 7B; [Team Olmo et al., 2025](#ref-olmo3-2025))
  and **32B+** (e.g., OLMo-2/OLMo-3 32B, [Team OLMo et al., 2025](#ref-olmo2-2025);
  [Team Olmo et al., 2025](#ref-olmo3-2025); or comparable same-family
  checkpoint) using identical tasks, examples, metrics, and routing.
- Compare the **gap to each model's own same-scale specialist**, not raw scores
  (a larger model can have higher absolute accuracy while still suffering more
  interference).
- Use comparable same-family base checkpoints where possible. If pretraining
  data, architecture, or tokenizer differ across scales, report the result as a
  comparison across checkpoints rather than a causal effect of parameter count.

### Data, budget, and language-retention controls

- Define "matched" as a matched **task family**, prompt/output convention, split
  policy, and budget—not shared sample IDs across unrelated corpora.
- Use single-source endpoints, then pairwise mixture fractions
  `0, 0.25, 0.5, 0.75, 1`, followed by selected three-way mixtures. Pilot a
  subset first; use three training seeds for confirmatory results.
- Report fixed optimizer-step/effective-batch comparisons **and** per-source
  samples, supervised tokens, modality tokens, numerical target elements,
  cumulative exposure, and device-hours.
- Hold within-task loss definitions and decoder weights fixed in static sampling
  sweeps. Do not confuse a sampling-weight change with a loss-weight change.
- Use fixed validation and sealed test sets, including sources with zero
  training weight. Select checkpoints with a declared validation-only rule (do
  not reuse the old SCITS combined-loss proxy).
- **Language-retention baseline:** start from the released base checkpoint (no
  mandatory extra text training). Evaluate fixed language-understanding suites
  (e.g., SciQ, [Welbl et al., 2017](#ref-welbl2017); ARC, [Clark et al., 2018](#ref-clark2018);
  + general-language suite) and causal LM NLL on a versioned, stratified general
  + scientific text sample from [Dolma](https://huggingface.co/datasets/allenai/dolma)
  ([Soldaini et al., 2024](#ref-soldaini2024)) (resolving the matching release
  for OLMo-1B July 2024, OLMo-3 7B, and the 32B+ checkpoint, or labeling it a
  pretraining proxy). Keep validation/test documents separate from any text
  co-training source and document potential overlap with materials text-generation data.

## Symmetric multi-task stack

| Modality | Language-output task | Modality-native scientific task | Notes |
| --- | --- | --- | --- |
| Crystal structure | [ALM Core](https://github.com/learningmatter-mit/alm) ([Edamadaka et al., 2026](#ref-edamadaka2026)): crystal structure, optionally with text, -> text generation/understanding | [ALM Gen](https://github.com/learningmatter-mit/alm) ([Edamadaka et al., 2026](#ref-edamadaka2026)): text description -> crystal-structure generation (CIF) | ALM uses Qwen3 ([Yang et al., 2025](#ref-yang2025)) and a MatterGen diffusion decoder ([Zeni et al., 2025](#ref-zeni2025)); integration with shared OLMo/PRISM is TBD. Select the [ALM-Bench](https://huggingface.co/datasets/LearningMatter/ALM-Bench) tasks/splits, matched non-LLM baseline, and structure-generation metrics at P0 |
| Time series | Existing SCITS TS -> language QA ([Wu et al., 2025](#ref-wu2025)) | Existing SCITS TS -> numerical quantile forecasting (quantile/pinball loss, CRPS; [Wu et al., 2025](#ref-wu2025)) | Already implemented on `scits-task-mixture-sweep`; stick to non-reasoning-trace data |
| DNA | Existing BioReason / KEGG DNA -> language QA (`StreamingMultimodalDataset`; [Fallahpour et al., 2025](#ref-fallahpour2025); [Kanehisa & Goto, 2000](#ref-kanehisa2000)) | [Random Promoter DREAM Challenge](https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022) ([processed data](https://zenodo.org/records/10633252); [Rafi et al., 2024](#ref-rafi2024)) DNA -> scalar expression regression (regression head; Pearson *r* / MSE) | Audit BioReason/KEGG splits and use a bounded nonpathogenic yeast subset for DREAM; keep homology/locus splits clean |
| Language retention | [Dolma](https://huggingface.co/datasets/allenai/dolma) LM NLL ([Soldaini et al., 2024](#ref-soldaini2024)) + SciQ ([Welbl et al., 2017](#ref-welbl2017)) / ARC ([Clark et al., 2018](#ref-clark2018)) + general-language suite | — | Versioned stratified general + scientific LM NLL and fixed language-understanding benchmarks |



## Implementation phases and acceptance gates

### P0. Lock the protocol, margins, and assets

Create a new study catalog under `experiments/` and common OLMo model presets
under `src/conf/model/` (`1B`, `7B`, `32B+`); leave the SCITS catalog/results
intact. Resolve whether ALM's tasks will be ported to the same OLMo scales; if
not, treat ALM as an exploratory reference rather than a matched-scale
comparison. Then predeclare task/source IDs, model revisions, freeze policies,
specialist/language-retention margins, stage budgets, seeds, and split
fingerprints. Validate staged assets and dependency compatibility before job
submission (do not assume ALM/MatterGen and other modality environments share
the same Transformers version).

**Gate:** offline configuration/asset preflight passes; one real forward/backward
for each requested route on an Aurora compute node has finite loss and expected
gradient ownership; unenabled modalities cannot consume data.

### P1. Add controlled mixed-source training

Extend the existing data mechanism with per-source modality/task metadata and
composition of modality-specific loaders. Reuse DNA and text processing from
`StreamingMultimodalDataset` and existing SCITS transforms; add the crystal
understanding and Edit routes and optional Tulu 3 text-only co-training.

Use **homogeneous microbatches** keyed by **`(modality, task)` source ID**
(synchronized across ranks by seed; defaulting to per-microbatch source
selection via `sample_every="microbatch"` so gradient-accumulation steps mix
across modalities/tasks, with `sample_every="step"` available when a pure
single-source optimizer step is needed) so all 6 M1 scientific tasks (ALM Edit,
crystal text generation/understanding, SCITS QA, quantile forecasting, DNA QA,
and DNA expression regression) and Tulu 3 co-training train in one run with
their native heads/losses and without missing-key padding or dummy targets.
Keep legacy SCITS sample-level mixing unchanged.

Use source-step probabilities with equal per-source batch sizes and report
realized exposure. Seed source selection explicitly so the exact source schedule
is reproducible and held fixed between static and adaptive-loss runs. Reject
missing/empty enabled sources instead of silently renormalizing; disable
dummy-data fallbacks.

**Gate:** source-frequency tests over 20,000 draws are within 2 percentage
points of requested fractions, zero-weight endpoints never sample excluded
sources, transforms preserve targets, and two-rank mixed-source training has no
DDP unused-parameter/reducer failure (including gradient accumulation across
source switches).

### P2. Generalize retention evaluation and TMA diagnostics

Generalize `src/training/validation.py` to dispatch by source modality/task while
keeping train/eval transforms identical. Extend the checkpoint evaluator and
trainer integration; preserve SCITS result compatibility.

#### Part 1 evaluation wiring audit

Status as of 2026-12-29, including the current worktree: **no end-to-end,
six-task evaluation matrix is qualified**. The KEGG evaluation wiring is
committed; full-split qualification remains outstanding. This audit covers ALM **Edit**, not the separate
ALM Gen task deferred beyond the current six-task run.

| Task | Existing evaluation foundation | Remaining wiring and qualification |
| --- | --- | --- |
| **ALM Core** (`alm_core`) | [The property evaluator](../../applications/omnimodal/eval_alm_property.py) derives target-free prompts from the training formatter and reads verified Orb caches for official LLM4Mat validation/test rows. It reports per-record parse/exclusion status, coverage, error metrics and a train-mean baseline. | Qualify checkpoint generation, ChatML stopping, source units and full-split metrics before interpreting results. Add held-out routes and separately reported metrics for description, applications, arXiv, CAMEL and MaScQA before claiming full Core coverage. Audit structural/text overlap across LLM4Mat, narratives and Edit training; narrative row holdouts alone do not ensure isolation. |
| **ALM Edit** (`alm_edit`) | [The Edit evaluator](../../applications/omnimodal/eval_alm_edit.py) supports five staged eval buckets, strict-input and oracle-composition protocols, checkpoint-to-CIF generation and basic geometry/composition checks. | Qualify structural similarity and bucket-specific edit metrics, a matched non-LLM baseline, and other checkpoints. Exclude eval targets across buckets: `csp`/`describe` lack upstream eval splits and share targets with `ood`; create and enforce the shared holdout before scoring. |
| **SciTS QA** (`scits_qa`) | [Joint checkpoint generation](../../applications/timeseries/eval_scits_joint.py) and deterministic parsing retain raw outputs and scores. | Independently verify per-dataset metrics and qualify full-split generation, including the revised MCQ format. |
| **SciTS numerical** (`scits_forecast`, historical route name) | [The joint numerical evaluator](../../applications/timeseries/eval_scits_numerical.py) reuses the training transform, interleaving and decoder statistics; it reports forecast and imputation cells separately. | Qualify full-split metrics and aggregation independently, including variable shapes, precision, and quantile/CRPS conventions. Existing mean-over-batches training loss is not a substitute. |
| **KEGG DNA QA** (`kegg_qa`) | The [Aurora evaluator](../../applications/bioreason/eval_kegg_aurora.py) supports saved joint-run config/checkpoint loading, separate natural/forced outputs, training-majority baseline, split fingerprints and exact overlap audit. | Preserve the existing splits for comparison with prior work and report their overlap limitation. Qualify other checkpoint types and single/batched consistency, and run a full split. This staged validation set is not independent of training. |
| **DREAM expression** (`dream_expr`) | [The checkpoint evaluator](../../applications/omnimodal/eval_dream.py) reuses the training dataset and collator and the target-free regression prediction path. It records split fingerprints and predictions, Pearson correlation, applicable MSE, invalid predictions, and a training-mean baseline. | Qualify checkpoint reload and single/batched predictions on a real model and a full held-out split; audit split provenance and sequence/homology leakage. Report test Pearson without test MSE while the test target-scale discrepancy remains unresolved. |

The currently staged SciTS numerical shards contain 14,033 forecasting and
1,814 imputation training records, and 1,560 forecasting and 200 imputation
validation records. The numerical shards were rebuilt with explicit
`history_value_channels` and `history_has_observation_mask` metadata. Every
input, input observation mask, target and target-validity mask was compared
against its original SciTS file. An independent pass checked unchanged sample
payloads and recomputed loader statistics for all 17,607 records. All targets
fit the configured 720-by-10 decoder. The active numerical manifest SHA-256 is
`f9a6ea28c39aa933604ded7ff295d1c2865f89b01094cc33407c4930767c62db`;
the original shards are preserved at
`/flare/ModCon/pemami/data/SciTS-task-split/numerical-unqualified-9285330`.
Qualification and independent-check logs are under
`/flare/ModCon/pemami/outputs/scits-layout-9285330`. A real-data smoke
processed one validation example of each numerical task through the joint
transform and mixed collator; it does not qualify checkpoint predictions.
The [layout qualification record](../../experiments/omnimodal_scits_layout_qualification.json)
pins the rebuilt manifest used by the historical length audit.

The target mask identifies **valid ground-truth cells**, not which cells were
missing in the input. The imputation evaluator intersects that mask with the
inverted input observation mask; this yields 14,557 training and 1,618
validation cells in the qualified data. Full-split evaluator qualification
remains outstanding.

For multivariate-to-univariate forecasting, the numerical evaluator resolves
target channel names against the original SciTS source metadata to select the
matching history baseline, and fingerprints that metadata in its output. It
preserves the checkpoint's training-time decoder normalization: decoder output
channel zero uses history channel zero's statistics even when the target is
another history channel. The output records both mappings; this mismatch limits
interpretation of those forecasts and should be corrected in future training.

### Joint evaluation additions (2026-12-30)

* **SciTS numerical:** `python -m applications.timeseries.eval_scits_numerical
  --checkpoint /path/to/checkpoints/step_final --val-shards /path/to/numerical/val_shards
  --device xpu --output /path/to/new-results.json`. Omit `--limit-per-task` for
  a complete pass. The evaluator reports cell-weighted MAE, MSE, pinball loss,
  quantile crossings, and a CRPS approximation obtained by integrating pinball
  loss with constant predicted quantiles in both tails. Forecasting uses the
  last observed input as its baseline; imputation uses the observed-history
  mean. Invalid predictions remain in coverage denominators. On the six-step
  frozen checkpoint, a one-record-per-task XPU smoke produced finite predictions
  for all 24 forecast cells and eight missing imputation cells. A subsequent
  first-ten-per-task smoke produced finite predictions for all 240 forecast
  and 73 missing imputation cells, with no exclusions. These are wiring
  checks, not full-split scores.
* **SciTS QA:** an exploratory LLM judge was removed: Olmo-3-7B-Instruct
  abstained on 17 of 23 outputs and hallucinated four labels, while all 23
  base-model judgments reached the token cap. The base-model run's source hash
  was unavailable, so it is not reproducible qualification evidence.
* **ALM Edit:** `python -m applications.omnimodal.eval_alm_edit --checkpoint
  /path/to/checkpoints/step_final --config /path/to/run/.hydra/config.yaml
  --source-root /path/to/alm-complete/generation --bucket ood --protocol
  strict_input --device xpu --output /path/to/new-results.json`. The
  `atomtxt`, `doping`, and `polymorph` buckets also require `--cache-root`
  pointing to the matching Orb generation directory. Strict mode currently
  recognizes only an explicit formula-and-atom-count prompt template; other
  rows are marked unavailable rather than borrowing target composition.
  `oracle_target` explicitly supplies the held-out target composition and is
  a separate, oracle-conditioned experiment. CIF parsing, cell geometry,
  minimum distance and composition checks are not measures of stability or
  structural similarity. Sampling disables autocast because the XPU lattice
  inverse rejects bfloat16; the accelerator backbone remains bfloat16. A
  one-record strict-input, four-step joint-checkpoint XPU smoke generated a
  parseable four-atom CIF with matching conditioned composition. A separate
  one-record oracle-conditioned smoke on `app` also produced a parseable,
  composition-matching CIF. A further oracle-conditioned `atomtxt` smoke
  exercised the cached input-crystal path and produced a matching CIF. The
  sampling settings and tiny checkpoint are smoke-only.
* **Core formation energy:** `applications.omnimodal.eval_alm_property`
  evaluates the PRISM checkpoint on an official LLM4Mat split, reports
  coverage and failure counts, and computes MAE, RMSE and MAD/MAE on the
  same valid predictions. For MP formation energy use
  `--dataset mp --property formation_energy_per_atom --unit eV/atom`.
  The train-mean baseline is computed from the staged training split.
  Structural train/evaluation independence has not been established.
* **Edit Table 3:** `applications.omnimodal.generate_alm_bench` generates
  candidate CIFs from input structures and instructions; it never uses the
  held-out target structure to choose the composition. `atomtxt` and
  `polymorph` preserve the input composition, while `doping` and `strain`
  apply the substitution specified in the prompt. The selected rows use
  the upstream hash ordering and the seed and row limit are recorded.
  The 500-row staged buckets contain 480 eligible `atomtxt` rows after
  excluding band gap and 500 rows in each other task. Six doping/strain
  instructions name a donor absent from the input; these remain failures in
  the denominator. The 500 staged strain prompts contain no explicit
  percentage, although the scoring target is in the row ID; scores therefore
  do not establish that the model followed a specified numerical strain.
  The first 100 selected row IDs per task matched the released evaluator.
  Synthetic success/failure examples matched its rates for all nine cells
  using a deterministic stand-in for relaxation; this is not a full
  real-potential parity study.

  `applications.omnimodal.score_alm_bench` reads the saved generation file
  in a separate environment. It reports six directional cells, polymorph,
  doping and strain, with every requested candidate slot in the denominator.
  It follows the released ALM evaluator at commit
  `0f627bff14e3413c868c63018548bcb548a2f8a0`: MatterSim-relaxed energies
  and geometries, the published structure matcher tolerances, a 0.5 Å
  distance check, and a 5 percentage point strain tolerance. As in that
  implementation, the formation-energy direction cell compares relaxed
  **total energy per atom** and does not gate on composition or validity;
  for density/volume, composition, geometry and distinctness are required.
  The scorer fails explicitly if relaxation itself errors rather than
  silently substituting unrelaxed values. Results are not yet qualified
  against the released checkpoint or established as paper-reproducible.

  On Aurora, prepare a separate environment without replacing its PyTorch:

  ```bash
  /opt/aurora/26.26.0/frameworks/aurora_frameworks-2025.3.1/bin/python \
    -m venv --system-site-packages /path/to/alm-bench-scorer
  /path/to/alm-bench-scorer/bin/python -m pip install --no-deps \
    -r requirements/alm-bench-scorer.txt
  ```

  This requirements file supplies the tested scorer imports on Aurora's
  frameworks stack, not all optional MatterSim applications. Obtain the
  MatterSim v1.0.0 1M potential separately; record its SHA-256. A synthetic
  unchanged-silicon pair passed through PRISM's scorer and full CPU
  relaxation and correctly failed the distinctness gate. XPU relaxation
  and complete benchmark scoring have not yet been qualified.
  Generate and score one task at a time:

  ```bash
  python -m applications.omnimodal.generate_alm_bench \
    --checkpoint /path/to/prism/checkpoint --config /path/to/config.yaml \
    --source-root /path/to/alm-complete/generation \
    --cache-root /path/to/alm-orbv3-cache/generation \
    --task atomtxt --device xpu --output /path/to/new-generations.jsonl
  /path/to/alm-bench-scorer/bin/python -m applications.omnimodal.score_alm_bench \
    --generations /path/to/new-generations.jsonl --device cpu \
    --potential /path/to/mattersim-v1.0.0-1M.pth --output /path/to/new-scores.json
  ```

  Repeat generation with `polymorph`, `doping`, and `strain`; the latter
  reuses the doping rows. Pass all four JSONL paths after `--generations` to
  score them in one Table 3 output. Doping alone does not require the
  potential. Generation and score files record checkpoint, dataset,
  generation, and potential hashes. Incomplete JSONL files cannot be
  scored. Scores alone do not rule out cross-bucket or equivalent-structure
  leakage.
* **KEGG:** pass `--config` with the saved run config and `--train-data` with
  the training Dataset (or use a DatasetDict with a train split). The
  evaluator reports training-derived majority accuracy alongside the explicitly
  labeled evaluation-label reference, exact sequence/question overlap and
  separate natural/forced predictions. A one-row, eight-token joint checkpoint
  XPU smoke completed with an empty forced answer; the full staged split audit
  again found 92/144 matching training sequence pairs and 144/144 matching
  training questions. This overlap precludes interpreting it as independent
  held-out evidence. The 1,159 staged training rows and 144 validation rows
  contain 185 and 95 distinct exact questions respectively. Grouping the
  pooled 1,303 rows transitively by exact question or either exact DNA
  sequence yields 98 components, the largest containing 100 rows. This is
  only a feasibility check: exact grouping does not detect homologous or
  overlapping loci. Preserve the existing training and evaluation splits,
  including their overlap, to remain comparable with prior KEGG work. Report
  the measured overlap with results and do not claim independent held-out
  evidence. The 92/144 and 144/144 counts above are for staged validation;
  they do not establish overlap counts for other splits.
* **DREAM:** test MAUDE targets are left in their original units, with MSE and
  the train-mean baseline's MSE suppressed. Report test Pearson correlation
  without fitting a conversion on test labels. Pearson measures linear
  association and is invariant to a positive affine rescaling, but does not
  establish calibration or correct nonlinear scale differences. Validation
  MSE remains meaningful in the training/validation target scale. If an
  authoritative conversion becomes available, an established affine
  conversion can be declared with all three
  of `--test-target-scale`, `--test-target-offset`, and
  `--test-target-transform-source`; it must not be fitted on the test labels.
  The source [evaluation notebook](https://zenodo.org/records/10633252/preview/Evaluation.ipynb)
  uses correlations on MAUDE test values but does not document such a mapping.
  The [challenge publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC12339383/)
  describes training expression as a weighted average of sorting bins and
  test expression as a MAUDE estimate from a separate experiment, but does
  not give a conversion between the released scales. Different target means
  alone do not establish a conversion; the mapping remains unresolved.

Questions for a later protocol decision: which additional explicit-composition
prompt patterns are safe for strict Edit evaluation; and which structural/edit
metrics and cross-bucket holdout should be required.

The DREAM evaluator accepts the run's saved Hydra config and checkpoint:

```bash
python -m applications.omnimodal.eval_dream \
  --checkpoint /path/to/checkpoints/step_final \
  --config /path/to/run/.hydra/config.yaml \
  --data /path/to/dream-promoter-2022 --split val \
  --device xpu --batch-size 2 --output /path/to/new-results.json
```

Omit `--limit` for a complete split; limited runs are marked incomplete.
Predictions use the checkpoint config's target destandardization, while the
constant baseline uses the mean recomputed from the training file. Metrics
exclude nonfinite predictions and report their count; the baseline is also
reported on that same valid subset. Undefined Pearson correlation is `null`.
`--no-autocast` disables evaluation autocast for precision comparisons;
the accelerator backbone is still loaded in bfloat16. Results record both
the autocast setting and backbone parameter dtypes. Keep the precision
protocol fixed across comparisons; the option does not guarantee bitwise
repeatability.
The staged test manifest reports a target mean of 0.158114, compared with
11.146762 for training and 11.149214 for validation. Their units/scaling have
not been reconciled; do not compare test and validation errors or interpret
test predictions as calibrated to MAUDE values without resolving that
discrepancy. Test Pearson correlation is reported as an association measure.
On the joint frozen six-step checkpoint, an XPU smoke evaluated the first
three validation records with batch sizes 1 and 2. All predictions were finite;
the largest single-versus-batched difference was 0.0625 in target units under
bfloat16 autocast. The three-example MSE and Pearson were independently
recomputed, but these results do not qualify checkpoint accuracy. Regression
destandardization now promotes half-precision outputs to float32 before
scaling, avoiding a second bfloat16 rounding in original units. On Aurora job
`9285680`, the same three validation examples gave standardized head outputs
`[-0.76171875, -0.8671875, -0.498046875]` with batch size 1 and
`[-0.765625, -0.859375, -0.5]` with batch size 3. The corresponding maximum
difference after float32 destandardization was about 0.01852. The difference
therefore already exists before destandardization; its upstream source and
impact across the full split remain to be characterized.
On job `9285767`, forward hooks showed the first measured difference already
at the DNA encoder output: for batch size 1 versus 3, per-example maximum
absolute differences were 0.0925, 0.2012 and 0.1135. Differences also appeared
in the DNA projector, backbone and regression head. The encoder differences
alone do not establish which kernel or precision choice causes them; compare
repeated identical runs and selectively disabled autocast before changing the
evaluation protocol.
On job `9285823`, a two-example diagnostic found a maximum DNA-encoder
difference of 0.1399 even between repeated batch-size-one runs under bfloat16
autocast. Disabling autocast just for the encoder reduced the corresponding
maximum to 0.000115; differences elsewhere in the backbone remained. This
implicates the encoder's autocast execution path but does not identify a
specific kernel or qualify full-split metrics.
The precision-mode diagnostic completed successfully as Aurora debug job
`9290147`. For two examples, the largest repeated batch-size-one DNA-encoder
difference on valid tokens was 0.24561 under autocast and 0.0000916 with
autocast disabled only for the DNA encoder. Batch-size-one versus batch-size-two
valid-token maxima were 0.18342 and 0.0000625 respectively. Standardized
regression outputs matched between those batch sizes in the encoder-only
float32 mode, versus a maximum difference of 0.0078125 under autocast, but
downstream backbone differences remained; two examples do not establish
full-split stability. Disabling all autocast still left a bfloat16 backbone
and a maximum standardized regression difference of about 0.001946 between
batch sizes. Repeated-run differences mean the batch comparison alone cannot
isolate a batch-size effect. These observations do not identify the responsible
kernel or prove that autocast is generally unsafe. A duplicate capacity-queue
submission (`9290618`) was canceled while queued once the completed result was
recognized.

The Core property evaluator requires the property and its source unit to be
declared explicitly, for example:

```bash
python -m applications.omnimodal.eval_alm_property \
  --checkpoint /path/to/checkpoints/step_final --config /path/to/run/.hydra/config.yaml \
  --source-root /path/to/alm-complete/understanding/describe \
  --cache-root /path/to/alm-orbv3-cache/understanding/describe \
  --dataset cantor_hea --property Ef_per_atom --unit '<verify-source-unit>' \
  --split validation --device xpu --output /path/to/new-results.json
```

The source unit remains an unverified declaration, not a conversion. Evaluation
includes cache exclusions and malformed outputs in coverage counts. MAD/MAE
uses the target mean absolute deviation of the valid-prediction subset; the
train-mean baseline is reported both on that subset and all valid targets.
The evaluator checks staged split counts and fingerprints, but does not establish
structural independence from training or other ALM tasks.

### ALM Bench Table 3 evaluation (in progress)

PRISM separates model inference from scoring so MatterSim does not modify the
training environment. Create a Python 3.12 environment inheriting the Aurora
frameworks packages and install the scorer requirements without replacing
site PyTorch:

```bash
python -m venv --system-site-packages /path/to/alm-bench-scorer
/path/to/alm-bench-scorer/bin/python -m pip install --no-deps \
  -r requirements/alm-bench-scorer.txt
```

Provide a local MatterSim v1.0.0 1M potential to the scorer. The package's
other optional dependencies are not installed by this minimal recipe. On Aurora
job `9290852`, a full CPU relaxation of a synthetic two-atom silicon structure
succeeded, and the PRISM scorer correctly rejected an identical candidate for
volume increase. The same setup failed on XPU with a CPU/XPU tensor-device
mismatch inside MatterSim; use CPU scoring unless a target stack is independently
qualified.
Generate one file for each of `atomtxt`, `polymorph`, `doping`, and `strain`:

```bash
python -m applications.omnimodal.generate_alm_bench \
  --checkpoint /path/to/prism/step_final --config /path/to/run/.hydra/config.yaml \
  --source-root /path/to/alm-complete/generation \
  --cache-root /path/to/alm-orbv3-cache/generation \
  --task atomtxt --device xpu --num-samples 8 --seed 0 \
  --output /path/to/new-generations.jsonl

/path/to/alm-bench-scorer/bin/python -m applications.omnimodal.score_alm_bench \
  --generations /path/to/new-generations.jsonl --potential /path/to/mattersim-v1.0.0-1M.pth \
  --device cpu --output /path/to/new-scores.json
```

Use the same commands with the other task names and distinct output paths.
Pass all four generation paths after a single `--generations` to combine the
nine cells; `all_cells_present` indicates whether every cell was represented.
`strain` uses the official doping rows. Compositions are derived from the
input structure and the substitution instruction, never from target structures;
unavailable compositions, cache exclusions and missing generations count as
failed candidate slots. The JSONL footer is required to reject interrupted runs.
The scorer uses the released ALM implementation at commit
`0f627bff14e3413c868c63018548bcb548a2f8a0` as its reference: directional
formation-energy success is the sign of the relaxed MatterSim energy change,
without composition or geometry gates; density and volume additionally require
matching composition, valid geometry, and distinct structure. Polymorph uses
lower relaxed energy with those gates; doping rejects naive relabeling; strain
additionally uses a strict 5-percentage-point relaxed volume-change tolerance.
The formation-energy rule differs from the paper's general validity language,
so report the exact implementation and do not claim paper-level reproduction
without further qualification. Metrics are candidate-level, not best-of-K.
Sampling, row selection and any train/eval structure overlap must also be
disclosed; the staged 500-row pools do not by themselves establish the paper's
five-run row selection or structural independence.

The released checkpoints use a different architecture. For a comparison, use
the same PRISM scripts with `--model-format released-alm`, omit `--config`,
set `--orb-checkpoint-sha256` to the cached Orb encoder hash, and point
`--checkpoint` at the released `alm-core` or `alm-edit` directory. This path
requires the pinned upstream ALM checkout and patched MatterGen checkout on
`PYTHONPATH`, plus their inference dependencies; it uses the upstream model
loader, not PRISM weights. Core uses the upstream property prompt and PRISM's
strict JSON parser and metrics. Edit uses the upstream bridge with PRISM's
input-derived compositions and the same PRISM Table 3 scorer as above. These
adapters have only the limited real-data smoke qualification described below.

On synthetic structures, all nine PRISM cell rates matched the released
implementation using the same mocked relaxation, including failed candidate
slots. For seed 0, the staged eligible row order also matched the released
selector: 480 atomtxt rows and 500 each for polymorph, doping and strain. Six
doping/strain rows have a donor absent from the input; they remain failures.
These are focused protocol checks, not a full benchmark comparison.

On Aurora job `9290852`, the released Core checkpoint evaluated the first 16
staged MP validation formation-energy records using PRISM's parser and
metrics. All 16 outputs parsed; MAE was 0.0583 and RMSE 0.0801 in the declared
eV/atom unit, versus 0.8444 MAE for the train-mean baseline (125,825 training
targets). MAD/MAE was 14.47. The declared unit has not been independently
verified, and this small, nonrandom subset is not a full-split result. A
second run on the same records produced slightly different predictions, so
these XPU outputs are not bitwise reproducible.

The released Edit checkpoint generated one candidate per row with 1,000
diffusion steps for real ALM Bench records. PRISM's isolated scorer accepted
both doping candidates, neither polymorph candidate, and neither strain
candidate; it also accepted one formation-energy-increase and one
density-decrease candidate. CPU MatterSim relaxation was used where required.
These are execution smokes, not Table 3 estimates: there are only one or two
rows per cell, one candidate per row, and four of the nine cells were not
exercised on real data. The scorer's formation-energy decision follows the
released sign-only rule described above. Neither these results nor the staged
splits establish independence from released-model training.

#### Within-modality pair workflows

The three `pair_*_no_text` presets train on 50% per scientific task and no
text, with frozen backbones and 1,000 optimizer steps. Their experiment overrides
are in `experiments/omnimodal_pair_{crystal,time_series,dna}.yaml`.
Periodic validation runs every 250 completed steps and appends task losses to
`validation_losses.jsonl`. It caches up to eight fixed held-out batches per
task: Tulu eval, MP formation energy for Core, atomtxt for Edit, SciTS QA
and numerical validation, KEGG validation, and DREAM validation. These are
loss probes of representative subsets, not full-task validation losses.

The matching LoRA training configurations are
`experiments/omnimodal_pair_{crystal,time_series,dna}_lora.yaml`. Select a
`pair_*_no_text` preset with `REGIME=lora` in
`applications/omnimodal/submit_omnimodal_aurora.sh`; the pair files explicitly
enable LoRA, while `REGIME=lora` selects them and supplies the catalog's LoRA
hyperparameters. LoRA uses the same
training mixture and validation cadence, with rank 32, alpha 64, and dropout
0.05. These configurations have not been qualified end-to-end. The pair
workflow scripts still launch frozen training only, and the SciTS and KEGG
checkpoint evaluators explicitly reject LoRA checkpoints; do not treat these
configurations as ready for automated post-training scoring.

The three `applications/omnimodal/launch_pair_*.sh` scripts submit a training
job followed by a dependent evaluation job. Set `PRISM_PROJECT`; for crystal,
also set `PRISM_MATTERGEN_PYTHONPATH` to the qualified patched dependencies.
Optional `PRISM_QUEUE`, `PRISM_TRAIN_WALLTIME`, `PRISM_EVAL_WALLTIME`, and
`RUN_DIR` select resources and output location. Run the scripts using `bash`
from the repository root. Post-training evaluation requires an exact
1,000-step final checkpoint and writes results under `evaluation/`; failure
does not write `complete.json`.

The Edit evaluation selects eight deterministic rows in each Table 3 cell,
generates eight candidates per row with 1,000 diffusion steps, and scores in
the isolated CPU MatterSim environment. Other downstream evaluations use
their validation splits. This subset is not the full benchmark.

On Aurora debug job 9291221, the earlier 10%-text pair configurations completed
short six-XPU training smokes on staged data, logging losses twice and continuing
between validation events. An intentionally missing KEGG validation root failed on both ranks
of a two-XPU smoke without writing a final checkpoint. Short-run checkpoints
were reloaded by both task evaluators for each pair on held-out examples. The
Edit smoke used one candidate and two diffusion steps, followed by the
isolated CPU scorer; it does not qualify the production Table 3 run. These
short runs do not establish benchmark scores, full 1,000-step training,
end-to-end PBS dependency execution, or sufficient training and evaluation
walltimes. A minimal capacity-queue dependency check passed: both jobs exited
successfully, with the downstream job running after the upstream job.

On the current Aurora stack, add the released-model Python packages without
replacing platform PyTorch, and use the patched MatterGen environment described
in [the MatterGen XPU setup](../../applications/material_science/mattergen_xpu/README.md):

```bash
/path/to/prism-python -m pip install --no-deps --target /path/to/alm-inference-deps \
  -r requirements/alm-released-inference.txt
export PYTHONPATH="/path/to/alm-inference-deps:/path/to/mattergen-deps:/path/to/mattergen:/path/to/alm/src/alm:/path/to/alm/src/alm/utils:/path/to/alm/src/alm/eval/lib:/path/to/alm/src/alm/eval/generation:/path/to/alm/src/alm/inference:/path/to/alm/src/alm/train:$PWD"
```

Set the Hugging Face cache to contain the exact Qwen3-8B base model and tokenizer
before enabling offline mode. Released-model inference uses ALM's SDPA path
rather than its CUDA-only FlashAttention default. The `alm-edit` directory
must contain the full fine-tuned language model, projector, bridge and CSP
backbone. A successful import or scorer test does not qualify those components.

The same six-step checkpoint in Aurora job `9285680` processed three
`cantor_hea` validation samples with 64 generated tokens each: all three
outputs were malformed, hit the token limit and echoed/repeated prompt text.
This confirms failure accounting on the actual checkpoint, not model accuracy
or full-split qualification.

Edit composition cannot be uniformly taken from held-out targets without
leakage: a staged `app/eval` prompt requests a transparent conducting oxide
without specifying a formula, whereas the fixed-composition CSP sampler
requires exact atomic numbers. Even a reduced formula in a `csp` prompt does
not by itself specify the target cell's atom count.

**Decision:** Implement and report two separate Edit protocols:

1. **Strict input-only:** use composition and cell size only when the task
   prompt and permitted inputs determine them. Mark cases without sufficient
   information unavailable; do not substitute target information.
2. **Oracle-conditioned:** supply the held-out target's exact composition and
   atom count. Label these results as oracle-conditioned, not unrestricted
   generation.

The shared checkpoint loader's `crystal_edit` route initializes the lazy
MatterGen backend before restoring weights and rejects missing or mismatched
decoder parameters. This prevents a trained bridge from being silently ignored,
and the Edit evaluator now has the limited checkpoint-to-CIF smoke above.
Full protocol and metric qualification remain pending.

For the staged 500-row eval split of each bucket, exact equality of the
input and target element **multisets** holds for 135 `atomtxt` and 329
`polymorph` records, and 0 `doping` records. All 500 `app` and all 500 `ood`
records lack an input structure. Thus even copying an input composition does
not generally reproduce the target cell composition. These are exact ordered-
independent element counts, not reduced-formula or structure matching. The
audited `eval/shard-000000.tar` SHA-256 values are:

| Bucket | SHA-256 |
| --- | --- |
| `atomtxt` | `38c8e0bf7e96032378ba4527a828816992dfc32d13ca802a8dc56fed3fb5d36a` |
| `polymorph` | `102a6223c96e5b817ffe6a99eff4b18edd29126a626bc67ea0343f1ee4a4ae6c` |
| `doping` | `4b3292075a47d7d359dc66c4ef873f91be9d1a67157fcc85351c4b0177597fb0` |
| `app` | `263a105a4f1e872a8f23676d98eb87310c8db8af4b55e0bbf0d3463a85da3f04` |
| `ood` | `7e429f78a9407c71a74befdc7af627cdbaa07fdf3c313b4e4d78edbbaa9ef0c4` |

To regenerate these shards without overwriting an existing dataset:

```bash
python -m applications.timeseries.qualify_scits_numerical \
  --source /path/to/old/numerical --output /path/to/new/numerical --workers 12
```

The official SciTS `process/eval.py` dispatches separately by dataset ID.
Single-label and multi-task classification report macro F1 over observed
ground-truth classes, with `1e-6` added to the F1 denominator; multi-label
classification averages per-class binary F1. Anomaly and event detection use
binary F1; MCQ instead reports accuracy and unweighted average recall. Its
anomaly path skips unparseable yes/no outputs, whereas event detection treats
anything other than `yes` as negative; report these behaviors and failure
counts explicitly rather than hiding them. The official inference template
requests direct labels, while the staged training targets are often
explanatory `gt_text`; prompt and output parsing need qualification before
scores can be compared. Official numerical evaluation reports MAE and
relative MAE, with imputation scored only at input positions marked `X`.

#### Joint SciTS QA checkpoint evaluation

The provisional [joint evaluator](../../applications/timeseries/eval_scits_joint.py)
reads held-out text shards and a checkpoint with its original Hydra config:

```bash
python applications/timeseries/eval_scits_joint.py \
  --checkpoint /path/to/checkpoints/step_final \
  --config /path/to/.hydra/config.yaml \
  --val-shards /path/to/SciTS-task-split/text/val_shards \
  --device xpu --max-new-tokens 128 --output /path/to/scits-qa.json
```

For the Aurora 2025.3.1 framework environment, load its matching oneAPI
libraries and the HDF5 module before running the evaluator:

```bash
source /opt/aurora/26.26.0/oneapi/setvars.sh --force >/dev/null 2>&1
module load hdf5/1.14.6
```

Without HDF5, importing the training configuration fails before inference.
Set the usual offline Hugging Face cache variables and make the local
MatterGen dependencies available when the checkpoint contains its backend.

It reuses the joint training transform, time-series markers, token budget,
collator and target-free `Question: ...\nAnswer:` prompt. It runs one sample
at a time with greedy decoding and the tokenizer's EOS. The training-length
exclusions, split/checkpoint/config hashes, raw continuations, generation-cap
hits, structured ground truth, parsed labels and parse failures are retained.
It rejects non-interleaved models, ambiguous token boundaries, checkpoint
mismatches and LoRA checkpoints rather than silently evaluating the wrong
model. `--limit` is a deterministic first-N smoke subset, not a representative
per-dataset sample. For an exploratory audit, `--sample-per-dataset 25
--sample-seed 0` selects up to 25 IDs per dataset before generation, without
using labels or outputs. The output records available/selected counts and
length exclusions; the resulting balanced subset is not a full-split score.
`checkpoint_step` retains legacy string tags such as `"final"` when the saved
metadata does not contain a numeric step.
On the staged validation split, a five-per-dataset selection contains 115
examples across 23 datasets out of 3,234 total. Rare labels or positive events
are not guaranteed to appear.
On Aurora job `9285823`, the corrected environment loaded the non-LoRA KEGG
specialist checkpoint from job `9283863` and generated three held-out
`ASU01_ASG02` examples on XPU. All three continuations were repetitive,
reached the 64-token cap, and were unparseable. This confirms a narrow
checkpoint/generation smoke, not joint-checkpoint qualification or model
accuracy.
The same allocation also loaded the six-step frozen joint checkpoint, including
its lazy MatterGen backend, and generated one held-out example from each of
23 datasets. No samples were excluded; all 23 outputs were unparseable and 21
reached the 64-token cap. This is a wiring smoke, not a
representative estimate of model or parser performance.

The deterministic [scorer](../../applications/timeseries/score_scits_qa.py)
accepts only unambiguous dataset-specific answers, using `class_list` as the
classification vocabulary and never using the gold label to parse. MCQ
training targets start with the answer letter followed by a period and the
original explanation; the prompt asks for the same format. The parser reads
only an explicit leading choice or a complete legacy direct-answer form.
MCQ `f1_all` is macro F1 over observed gold and predicted labels, with
unparseable outputs counted as false negatives; `f1_parsed` and `uar_parsed`
exclude them. Other task F1 scores are parsed-only. Coverage and accuracy over
all non-excluded examples are also reported. Event timestamp MAE uses parsed timestamps among
true-positive detected events, with its own eligible/parsed counts. These are
not the official raw-output evaluator's failure policies; do not label them
official scores or compare them without a matched protocol. The offline scorer
also accepts JSONL records with `"metadata"` (the shard `.meta.json` payload)
and `"prediction"` via `--predictions ... --output ...`.

The reformatted shards are intended for new training and matched evaluation;
an older checkpoint has not been trained on the added instruction or target
format. Treat its evaluation under the new prompt as a separate protocol.
To regenerate a separate text dataset without changing split membership, use
`python -m applications.timeseries.reformat_scits_mcq --source /path/to/text
--output /path/to/new-text`. The command refuses to overwrite an existing
directory and verifies each rewritten sample before publishing its manifest.
On Aurora job `9290123`, the active `SciTS-task-split/text` shards were
regenerated and the originals archived at
`/flare/ModCon/pemami/data/SciTS-task-split/text-before-mcq-9290123`.
An intermediate first-pass rewrite is preserved separately at
`/flare/ModCon/pemami/data/SciTS-task-split/text-mcq-first-pass-9290123`;
it does not contain the final period-specific instruction.
The 28,515 training and 3,234 validation samples retain their original
membership and non-MCQ payloads; 650 training and 66 validation MCQs were
reformatted. Their target choices and tokenizer prompt boundaries were checked
against the structured labels and the omnimodal OLMo tokenizer. The active
manifest SHA-256 is
`0098949cb8bc7fc1f1446786a5008d8ee0a1e0b40d20ce3bd7ec9e9b0d10f1a4`.
An XPU smoke with the earlier six-step joint checkpoint evaluated one
validation example from each MCQ task without exclusions; both continuations
were unparseable and hit the 64-token cap. This tests the evaluation wiring,
not the performance of a model trained on the new format.

Qualification remains open beyond the small non-LoRA XPU smoke: independently
audit parsed successes and failures on a stratified validation set, test other
checkpoint types and split provenance, and freeze the parser and
metric/failure policy before test-set scoring.
During parser development, all 3,234 staged validation `gt_text` strings parsed
to their corresponding structured labels, including all 150 positive event
timestamps. The rules were adjusted using this validation data; this is a
self-consistency check, **not** an independent audit of model predictions.
The same 3,234 staged captions had stable prompt/answer token boundaries
with the current omnimodal OLMo tokenizer.

The earlier two **training probes** were a step-3 PHU01 specialist response
repeating `. as` and a step-0 joint BIU02 response consisting of repeated
punctuation. Each contains 256 generated IDs; neither expresses a label and
the parser abstains on both. Neither these training probes nor the 23-example
held-out smoke qualifies parser precision or full-split metrics.

**Shared blockers and execution order:**

1. **Freeze the evaluation contract:** fingerprint each split and fixed subset,
   including exclusions and IDs; define native metrics, aggregation, baselines
   and failure denominators before comparing runs. Keep validation for
   development and reserve test data for the final predeclared comparison.
   At the current staged paths, all 24 LLM4Mat validation and test cache
   manifests are present. Test `shard-000013` was rebuilt with 9,629 usable
   records and 371 empty-CIF exclusions recorded by key in its manifest; the
   source and feature hashes and all paired records were verified. Account for
   those exclusions in evaluation denominators rather than silently omitting
   them. The original incomplete cache was preserved.
2. **Make generation correct:** [UnifiedTransformer.generate](../../src/model.py)
   now preserves interleaved modality masks and left-pads valid tokens. Offline
   tiny-Qwen tests compare padded batches with unpadded crystal, time-series
   and DNA examples. KEGG continuation decoding also retains the first
   generated token; the earlier KEGG smoke predates these fixes. Qualify the
   paths with real checkpoints and devices before treating batching as validated.
3. **Build one offline matrix runner:** load each full checkpoint and its
   tokenizer/model/decoder configuration and evaluate **all six tasks**,
   including tasks with zero training weight. Preserve per-example outputs,
   source/checkpoint/cache hashes, seeds, counts and explicit missing/error
   status; missing tasks, empty splits and nonfinite metrics must make a run
   incomplete. Qualify Zone A and native checkpoint formats and LoRA handling.
   Use consolidated full checkpoints for FSDP until sharded evaluation is
   validated, never a rank-0-only forward through a live sharded model.
4. **Only then wire optional periodic evaluation:** the current Zone A periodic
   branch chooses KEGG *instead of* the other registered evaluators when KEGG is
   enabled; generic evaluation is limited and catches errors. Native per-source
   validation is time-series-only and skips FSDP. Neither is the six-task
   matrix. Add safe synchronization, complete task dispatch and explicit errors.
   Add TMA and the separate language-retention suite as supporting evaluations.

**Acceptance:** a real saved checkpoint completes all six held-out routes on
fixed examples with no target leakage into prompts; independent metric
recomputation matches, failures remain in the accounting, and identical sample
IDs are scored for specialist and joint checkpoints. Smoke tests alone do not
qualify full-split metrics or demonstrate training convergence.

Report every `(modality, task)` source in its own native units: task-appropriate
text-generation/understanding metrics for ALM Core, predeclared crystal
validity/composition/structure and edit metrics for ALM Edit, quantile/CRPS loss by valid
target counts for SCITS forecasting, and Pearson *r* / MSE for DREAM
expression regression, plus explicit counts/errors. Select the ALM-compatible
generation metrics and evaluation sets at P0; do not average unrelated raw
losses into a universal score.

Add **Token-level Modality Alignment (TMA)** ([An et al., 2026](#ref-an2026)) as a
**supporting diagnostic** on the language-output tasks measuring
alignment/attention between non-text modality tokens and response tokens.
Interpret TMA as supporting evidence about changes in alignment, not as proof
that a representation was erased or suppressed.

Use offline full-checkpoint evaluation initially, particularly for FSDP (never a
rank-0-only forward through a sharded live model). Missing task results or
nonfinite losses must mark the run incomplete. Evaluate identical subsets across
checkpoints, including zero-training-weight sources.

**Gate:** independently aggregated results match evaluator output; baseline
frozen text predictions are invariant under unchanged tokenizer/routing; every
checkpoint produces the full evaluation matrix plus TMA logs.

### P3. Matched-task interference, frozen connectors, adaptive balancing, merging, and scale check

1. **Specialist qualification & single-task specialists:**
   - Train **direct encoder-to-task-head baselines (no LLM)** for the numerical
     tasks on identical splits/supervision. For crystal-structure generation,
     compare with the matched non-LLM generator predeclared at P0; report both
     types of baseline separately rather than conflating them as encoder-head
     predictors.
   - Train **single-task PRISM specialists** at `1B` (and selected `7B` / `32B+`
     checkpoints) for all **6 `(modality, task)` sources** across the declared
     freeze regimes.
   - Train **within-modality 2-task baselines** (crystal text generation +
     crystal-structure generation, TS text+forecast, DNA text+expression; 1
     projector per modality) to separate within-modality task interference
     from cross-modality interference.
2. **Competitive frozen-connector baseline (`1B`, `7B`, `32B+`):** assemble the
   3 independently trained 2-task per-modality frozen-LLM connectors around the
   unchanged frozen LLM and evaluate all 6 tasks + base language (keeping
   disjoint-route assembly separately as the implementation sanity check).
3. **Static joint mixture sweeps** (`1B`):
   - within-modality text-vs.-modality-native-task sweeps
     (`0, 0.25, 0.5, 0.75, 1`),
   - cross-modality pairwise sweeps on language-output tasks and on
     modality-native scientific-output tasks,
   - full **6-task joint mixtures** across all three modalities (with and
     without a base-language co-training source).
4. **Adaptive-loss joint training** (`1B`, then `7B` and `32B+`): dynamic
   per-task loss balancing across all 6 `(modality, task)` sources (e.g.,
   M2-Omni-style adaptive balancing, [Guo et al., 2025](#ref-guo2025); or
   AMD-style adaptive mutual distillation, [Li et al., 2026](#ref-li2026))
   using the **exact same fixed source schedule** as static joint training.
5. **Merged specialists** (`1B`, then `7B` and `32B+`): **shared-LoRA specialist
   merging** combining the 3 single-modality 2-task specialists (1 projector per
   modality, matched routing) — and separately reporting the **task-routed**
   6-specialist merge (explicitly labeled as task-routed) — with full specialist
   + merge-tuning cost accounted for.
6. **Decisive scale check (`7B` and `32B+`):** repeat the preselected 6-task
   comparison — **task-appropriate no-LLM baseline, single-task PRISM specialist,
   assembled 2-task frozen connectors, static joint LoRA, adaptive-loss joint
   LoRA, and merged shared-LoRA** — at `7B` and `32B+`, comparing both
   task-appropriate baseline -> single-task and single-task -> shared gaps on all 6 scientific
   tasks plus base language.

**Headline result:** at each scale
(`1B`, `7B`, `32B+`), report which method—if any—meets **all 6 same-scale
scientific margins and the base-language margin in one checkpoint**, and at what
training cost (separating **matched exposure** from **matched compute**),
alongside task-appropriate baseline -> single-task gaps, 3-seed confidence intervals,
and TMA alignment diagnostics. When a method fails, attribute the deficit to the
limiting task and stage (LLM interface, within-modality 2-task, or full 6-task
sharing).

**Gate:** three-seed confirmatory runs at `1B` and decisive multi-scale runs at
`7B` and `32B+` with sealed test evaluation against the predeclared margins.
Record a clear go/no-go decision on whether to proceed to
[Part 2](./omnimodal_sequential_replay_plan.md).

## Focused validation and delivery order

Use existing tests first: `tests/test_scits_task_mixture.py`,
`tests/test_task_validation.py`, and `tests/test_native_checkpoint_resume.py`.
Add only new-behavior tests for mixed-source dispatch, frozen-gradient
invariance, deterministic source schedules, LoRA merge assembly, and retention /
TMA aggregation.

Implementation PR order: **P0–P2 infrastructure -> P3 1B sweeps (static,
adaptive-loss, merge) -> P3 7B & 32B+ FSDP validation and decisive scale
comparison**.

Run targeted CPU contract tests and launcher dry-runs before real one-node
Aurora DDP smokes. Test FSDP checkpoint/evaluation separately before 7B and
32B+ runs. Use current queue/project inputs and `PRISM_*` site roots; do not
reuse expired SCITS reservation defaults. No accelerator training should run on
login nodes. Preserve the original SCITS sweep behavior and result files
throughout.

## Bibliography

- <a id="ref-an2026"></a>**An, N. M., Kim, T., Yu, J., Shim, H., & Han, D. (2026).** Omni-Modal LLMs Know More Than They Say. *arXiv:2610.16135*. <https://arxiv.org/abs/2610.16135>
- <a id="ref-clark2018"></a>**Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018).** Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. *arXiv:1803.05457*. <https://arxiv.org/abs/1803.05457>
- <a id="ref-edamadaka2026"></a>**Edamadaka, S., Ramesh, K., Li, J., & Gómez-Bombarelli, R. (2026).** Atomistic Language Models Understand and Generate Materials. *arXiv:2606.21395*. <https://arxiv.org/abs/2606.21395>
- <a id="ref-fallahpour2025"></a>**Fallahpour, A., Magnuson, A., Gupta, P., Ma, S., Naimer, J., et al. (2025).** BioReason: Incentivizing Multimodal Biological Reasoning within a DNA-LLM Model. *arXiv:2505.23579*. <https://arxiv.org/abs/2505.23579>
- <a id="ref-golkar2026"></a>**Golkar, S., Kovalic, J., & Ho, S. (2026).** AI Mindmeld: A Latent Interconnect Protocol. *arXiv:2610.30215*. <https://arxiv.org/abs/2610.30215> (PDF: <https://polymathic-ai.org/papers/aimm.pdf>)
- <a id="ref-groeneveld2024"></a>**Groeneveld, D., Beltagy, I., Walsh, P., Bhagia, A., Kinney, R., et al. (2024).** OLMo: Accelerating the Science of Language Models. *arXiv:2402.00838*. <https://arxiv.org/abs/2402.00838>
- <a id="ref-guo2025"></a>**Guo, Q., Song, K., Feng, Z., Ma, Z., Zhang, Q., et al. (2025).** M2-omni: Advancing Omni-MLLM for Comprehensive Modality Support with Competitive Performance. *arXiv:2502.18778*. <https://arxiv.org/abs/2502.18778>
- <a id="ref-hu2021"></a>**Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021).** LoRA: Low-Rank Adaptation of Large Language Models. *arXiv:2106.09685*. <https://arxiv.org/abs/2106.09685>
- <a id="ref-ilharco2022"></a>**Ilharco, G., Ribeiro, M. T., Wortsman, M., Gururangan, S., Schmidt, L., Hajishirzi, H., & Farhadi, A. (2022).** Editing Models with Task Arithmetic. *arXiv:2212.04089*. <https://arxiv.org/abs/2212.04089>
- <a id="ref-kanehisa2000"></a>**Kanehisa, M., & Goto, S. (2000).** KEGG: Kyoto Encyclopedia of Genes and Genomes. *Nucleic Acids Research*, 28(1), 27–30. <https://doi.org/10.1093/nar/28.1.27>
- <a id="ref-li2026"></a>**Li, B., Feng, X., Huang, Y., Fu, C., Huo, W., et al. (2026).** Adaptive Mutual Distillation for Balanced Multi-Task Post-Training of Large Language Models. *arXiv:2610.02856*. <https://arxiv.org/abs/2610.02856>
- <a id="ref-li2023"></a>**Li, J., Li, D., Savarese, S., & Hoi, S. (2023).** BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. *arXiv:2301.12597*. <https://arxiv.org/abs/2301.12597>
- <a id="ref-rafi2024"></a>**Rafi, A. M., Nogina, D., Penzar, D., Lee, D., Lee, D., Kim, N., et al. (2024).** A community effort to optimize sequence-based deep learning models of gene regulation. *Nature Biotechnology*, 43, 1373–1383. <https://doi.org/10.1038/s41587-024-02414-w>
- <a id="ref-soldaini2024"></a>**Soldaini, L., Kinney, R., Bhagia, A., Schwenk, D., Atkinson, D., et al. (2024).** Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research. *arXiv:2402.00159*. <https://arxiv.org/abs/2402.00159>
- <a id="ref-olmo2-2025"></a>**Team OLMo, Walsh, P., Soldaini, L., Groeneveld, D., Lo, K., et al. (2025).** 2 OLMo 2 Furious. *arXiv:2501.00656*. <https://arxiv.org/abs/2501.00656>
- <a id="ref-olmo3-2025"></a>**Team Olmo, Ettinger, A., Bertsch, A., Kuehl, B., et al. (2025).** Olmo 3. *arXiv:2512.13961*. <https://arxiv.org/abs/2512.13961>
- <a id="ref-welbl2017"></a>**Welbl, J., Liu, N. F., & Gardner, M. (2017).** Crowdsourcing Multiple Choice Science Questions. *arXiv:1707.06209*. <https://arxiv.org/abs/1707.06209>
- <a id="ref-wu2025"></a>**Wu, W., Zhang, Z., Liu, L., Xu, X., Zhuang, J., et al. (2025).** SciTS: Scientific Time Series Understanding and Generation with LLMs. *arXiv:2510.03255*. <https://arxiv.org/abs/2510.03255>
- <a id="ref-yadav2023"></a>**Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023).** TIES-Merging: Resolving Interference When Merging Models. *arXiv:2306.01708*. <https://arxiv.org/abs/2306.01708>
- <a id="ref-yang2025"></a>**Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., et al. (2025).** Qwen3 Technical Report. *arXiv:2505.09388*. <https://arxiv.org/abs/2505.09388>
- <a id="ref-yu2023"></a>**Yu, L., Yu, B., Yu, H., Huang, F., & Li, Y. (2023).** Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch. *arXiv:2311.03099*. <https://arxiv.org/abs/2311.03099>
- <a id="ref-zeni2025"></a>**Zeni, C., Pinsler, R., Zügner, D., Fowler, A., Horton, M., Fu, X., et al. (2025).** A generative model for inorganic materials design. *Nature*, 639, 624–632. <https://doi.org/10.1038/s41586-025-08628-5>
- <a id="ref-zhai2023"></a>**Zhai, Y., Tong, S., Li, X., Cai, M., Qu, Q., Lee, Y. J., & Ma, Y. (2023).** Investigating the Catastrophic Forgetting in Multimodal Large Language Models. *arXiv:2309.10313*. <https://arxiv.org/abs/2309.10313>
