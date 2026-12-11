# Part 1: Omnimodal matched-task interference, joint training, and merging (P0–P3)

## Scope, core question, and decision criteria

Build on `scits-task-mixture-sweep`, starting from one base language model and
training on scientific image, time-series, and DNA tasks alongside general
language retention. This document is a plan, not an implemented experiment
harness or evidence of Aurora readiness. Sequential acquisition, experience
replay, and native scientific generation are deferred to
[Part 2: Sequential acquisition, replay, and native generation](./omnimodal_sequential_replay_plan.md)
(P4–P6).

The core scientific question of Part 1 is:

> **When all training data are available, can one model simultaneously match
> every scientific task specialist—across both language-output and numerical
> tasks—without sacrificing any scientific capability or base language
> performance, and does the answer change with base LLM scale?**

This plan is designed to separate three practically distinct outcomes:

1. **Data dilution:** a joint model underperforms only because each task saw
   fewer examples/tokens than its specialist.
2. **Shared-backbone interference:** a gap persists even at matched task
   exposure and under adaptive multi-task loss balancing.
3. **Merge-recoverable capability:** separately trained updates to the shared
   backbone from the same base checkpoint can be combined into one model that
   recovers specialist performance.

### Predeclared "joint training suffices" criterion

Define success **before** running sweeps:

- For **every** primary scientific task—including both language-output
  understanding tasks and numerical/non-text tasks such as SCITS forecasting—
  predeclare a practically acceptable gap to its **same-scale specialist**, so
  no scientific task can be sacrificed to improve another.
- Predeclare a **language-retention margin** relative to the starting base LLM
  checkpoint.
- Require **one single checkpoint** to meet **all** scientific-task and
  language-retention margins simultaneously, with uncertainty (three-seed
  confidence intervals). A strong average across tasks cannot hide the
  degradation of any individual scientific capability or language retention, and
  a wide confidence interval is inconclusive rather than evidence of
  equivalence.

**Decision gate for Part 2:**

- If static joint training, adaptive-loss joint training, or specialist merging
  meets every margin across scales, that is a complete, publishable stopping
  result showing when a scientific team can avoid a continual-learning pipeline.
- If a material gap survives exposure matching, adaptive balancing, and merging
  at 32B+ scale, that specific failure motivates (without presupposing the
  outcome of) sequential acquisition and replay in
  [Part 2](./omnimodal_sequential_replay_plan.md).

### Scope boundaries and narrow claims

- **Claim scope:** any observed gap is evidence about those **specific
  `(modality, task, dataset)` combinations**, not intrinsic properties of
  "image vs. DNA."
- **Symmetric multi-task design (6 primary scientific tasks):** every modality
  contributes **both** a language-output understanding task and a lightweight
  structured/numerical scientific prediction task (no heavy generative decoders
  in Part 1):
  - **Scientific image:** EO image -> text description (`BigEarthNet.txt`) and
    EO image -> 19-class multi-label land-cover classification
    (`BigEarthNet v1.0`, on the same images; ROCOv2 captioning + UMLS concept
    classification is an optional alternative).
  - **Time series:** TS -> language QA and TS -> numerical quantile forecasting
    (`SCITS`).
  - **DNA:** DNA -> language QA (`BioReason/KEGG`) and DNA -> scalar expression
    regression (`Random Promoter DREAM Challenge`, bounded nonpathogenic yeast
    subset).
  This lets Part 1 separate **within-modality multi-task trade-offs** (language
  vs. structured/numerical prediction, generalizing SCITS to all three
  modalities) from **cross-modality trade-offs**.
- **Separate corpora vs. paired reasoning:** "omnimodal" here means one retained
  model supports all acquired modalities and tasks. Separate-modality success
  does not require or demonstrate within-example cross-modal reasoning (which
  would need a paired-input dataset such as EHRXQA + MIMIC-CXR).
- **Explicit exclusions:** stick to datasets **without reasoning traces** for
  now; synthetic corruption and informative-missingness stress tests are out of
  scope. Heavy generative decoders (scientific image diffusion, DNA sequence
  generation) stay in [Part 2](./omnimodal_sequential_replay_plan.md) (P6).

The existing [SCITS study](../../scaling-studies/README.md) mixes text-answer
and numerical output tasks that **both consume time-series inputs**; its text
source is not text-only language pretraining replay. Part 1 generalizes that
dual-task pattern across image, time series, and DNA while adding base language
retention.

## What exists and what is missing for Part 1

The [main-branch modality status](https://github.com/AI-ModCon/PRISM/tree/main#modality-support-status)
lists text, image, time series, and DNA as supported, but does not establish
joint-training readiness for every combination.

| Area | Existing foundation | Missing for Part 1 (P0–P3) |
| --- | --- | --- |
| Sweep | [SCITS launcher](../../applications/timeseries/launch_scits_task_mixture.py), [catalog](../../experiments/LLM_timeseries_scaling.yaml), [weighted presets](../../src/conf/data/scits_task_mixture.yaml) | General modality/task axes, scientific dataset manifests, exposure and compute accounting, adaptive-loss and merge runners |
| Input model | [UnifiedTransformer](../../src/model.py) has separate encoders/projectors and an HF language backbone; SCITS already has a lightweight quantile head | A tested common OLMo configuration with image + time series + DNA, lightweight task heads (multi-label classification for image, scalar regression for DNA, quantile head for TS), compatible prompts/tokenizers, audited freeze policies, and shared-LoRA support |
| Training data | [MultiWebDataset](../../src/data/multi_webdataset.py) provides weighted source sampling and distributed shard discovery | Pipeline binds one modality per instance; modality-aware wrapper requires one modality and supports neither DNA nor pure text |
| Other data path | [StreamingMultimodalDataset](../../src/data/multimodal.py) already processes DNA/BioReason and text | Reuse these transforms without duplicating a second DNA implementation; connect to controlled source sampling and manifests |
| Batching | [MultimodalCollator](../../src/data/collate.py) handles common tensor shapes and optional numerical targets | Generic heterogeneous examples are unsafe: ordinary keys come from the first example and are indexed in every example |
| Evaluation | [Per-task validation](../../src/training/validation.py), [SCITS checkpoint evaluator](../../applications/timeseries/eval_task_val_loss.py) | Validation decoding is hardcoded to time series; trainer per-source evaluation is time-series-only and skipped under FSDP; TMA diagnostic not yet integrated |
| Checkpoints | [Distributed checkpoint code](../../src/training/distributed.py) saves weights, optimizer/scheduler, and data-progress metadata | Tokenizer/source fingerprints, clean LoRA/specialist export for merging, and validated FSDP checkpoint evaluation at 7B and 32B+ |

## Experimental controls

### Freeze regimes

| Regime | Trainable | Frozen | Role in Part 1 |
| --- | --- | --- | --- |
| Maximally frozen | Acquired input projectors; randomly initialized output heads | LLM, pretrained modality encoders | Negative control and implementation sanity check |
| LoRA-adapted LLM | Shared LLM LoRA adapters (base LLM weights, embeddings, and LM head frozen); acquired input projectors; randomly initialized output heads | Base LLM weights, embeddings, LM head, pretrained modality encoders (separately ablatable) | **Primary nontrivial shared-backbone and merging regime** across 1B, 7B, and 32B+ |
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

### Making the merge and adaptive-loss baselines nontrivial and fair

- **Do not overclaim maximally frozen assembly:** assembling independently
  trained projectors around an unchanged frozen LLM should reproduce each
  specialist under identical routing. Treat this as a required implementation
  check, not evidence that conflicting updates can be merged.
- **Primary merge comparison (shared LoRA):** train single-task specialists
  (for each of the 6 `(modality, task)` pairs, plus optional single-modality
  2-task specialists) from the exact same base checkpoint, retain each
  specialist's modality-specific modules (encoders/projectors) and task-specific
  lightweight heads, merge their updates to the shared LLM (e.g.,
  task-arithmetic / TIES / DARE / linear LoRA merging), and compare directly
  against joint LoRA training.
- **Fixed source schedule for adaptive loss:** hold the exact source-sampling
  schedule fixed between static joint training and adaptive-loss joint training
  (e.g., M2-Omni-style dynamic loss weighting or AMD-style adaptive mutual
  distillation) so that loss balancing is the **only** variable changed.
- **Honest cost accounting:** count **all** specialist training and merge
  hyperparameter/coefficient tuning toward the merge budget. Report
  **exposure-matched** comparisons (equal per-task examples/tokens) and
  **compute-matched** comparisons (equal total device-hours/FLOPs) separately.

### Base LLM scale control (`1B -> 7B -> 32B+`)

Base LLM capacity is a major confounder: poor interference at 1B and 7B does not
establish that a 32B+ backbone fails similarly. Move one decisive scale
comparison directly into P3 rather than deferring it:

- Start integration and full mixture sweeps on the sweep's OLMo-1B July 2024
  checkpoint.
- Repeat a preselected **specialist vs. static-joint vs. adaptive-joint vs.
  merged-specialist** comparison at **7B** (OLMo-3 7B) and **32B+** (e.g.,
  OLMo-2/OLMo-3 32B or comparable same-family checkpoint) using identical tasks,
  examples, metrics, and adaptation policy (shared LoRA).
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
  (e.g., SciQ/ARC + general-language suite) and causal LM NLL on a versioned,
  stratified general + scientific text sample from
  [Dolma](https://huggingface.co/datasets/allenai/dolma) (resolving the matching
  release for OLMo-1B July 2024, OLMo-3 7B, and the 32B+ checkpoint, or labeling
  it a pretraining proxy). Keep validation/test documents separate from any text
  co-training source and document potential overlap with scientific image papers.

## Scientific dataset candidates for Part 1 (symmetric multi-task stack)

Sources below were checked on December 11, 2026. These are recommendations, not
claims that data are staged on Aurora or that licenses permit every use.

| Modality | Language-output task | Structured / numerical scientific task | Notes |
| --- | --- | --- | --- |
| Scientific image (primary) | [BigEarthNet.txt](https://arxiv.org/abs/2603.29630) EO image -> text description | [BigEarthNet v1.0](https://doi.org/10.1109/IGARSS.2019.8900532) 19-class multi-label land-cover classification (linear head; mAP / macro-F1 / BCE) | Both tasks share the **exact same multi-sensor EO images** (optional [MMEarth](https://arxiv.org/abs/2405.02771) auxiliary sensors); cleaner licensing than medical corpora. Preserve multi-band/sensor inputs rather than forcing RGB-only natural-image preprocessing |
| Scientific image (alternative) | [ROCOv2](https://huggingface.co/datasets/eltorio/ROCOv2-radiology) radiology image -> caption | ROCOv2 fixed-label UMLS concept classification (multi-label head) | Start with one imaging type; audit article-level leakage and source licenses ([distribution notes](https://github.com/sctg-development/ROCOv2-radiology), including NC/SA restrictions) |
| Time series | Existing SCITS TS -> language QA | Existing SCITS TS -> numerical quantile forecasting (quantile/pinball loss, CRPS) | Already implemented on `scits-task-mixture-sweep`; stick to non-reasoning-trace data |
| DNA | Existing BioReason / KEGG DNA -> language QA (`StreamingMultimodalDataset`) | [Random Promoter DREAM Challenge](https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022) ([processed data](https://zenodo.org/records/10633252)) DNA -> scalar expression regression (regression head; Pearson *r* / MSE) | Audit BioReason/KEGG splits and use a bounded nonpathogenic yeast subset for DREAM; keep homology/locus splits clean |
| Optional paired multi-input | [EHRXQA](https://arxiv.org/abs/2310.18652) + [MIMIC-CXR](https://doi.org/10.1038/s41597-019-0322-0) | — | Optional follow-on check for paired image + structured-EHR QA where PhysioNet access is cleared and patient-level splits are enforced; not required for the 6-task core |
| Language retention | [Dolma](https://huggingface.co/datasets/allenai/dolma) LM NLL + SciQ/ARC + general-language suite | — | Versioned stratified general + scientific LM NLL and fixed language-understanding benchmarks |

**Recommended Part 1 stack:** BigEarthNet.txt + BigEarthNet v1.0 (image), SCITS
QA + forecasting (time series), and BioReason/KEGG + DREAM expression (DNA),
plus the language-retention suite. Declare scientific image preprocessing
explicitly (RGB mapping, multichannel intensity handling) rather than inheriting
natural-image augmentation silently.

## Implementation phases and acceptance gates

### P0. Lock the protocol, margins, and assets

Create a new study catalog under `experiments/` and common OLMo model presets
under `src/conf/model/` (`1B`, `7B`, `32B+`); leave the SCITS catalog/results
intact. Predeclare task/source IDs, model revisions, freeze policies,
specialist/language-retention margins, stage budgets, seeds, and split
fingerprints. Validate staged assets and dependency compatibility before job
submission (do not assume Intern-S2 and other modality environments share the
same Transformers version).

**Gate:** offline configuration/asset preflight passes; one real forward/backward
for each requested route on an Aurora compute node has finite loss and expected
gradient ownership; unenabled modalities cannot consume data.

### P1. Add controlled mixed-source training

Extend the existing data mechanism with per-source modality/task metadata and
composition of modality-specific loaders. Reuse DNA and text processing from
`StreamingMultimodalDataset` and existing SCITS/image transforms; add a
text-only causal LM stream.

Use **homogeneous microbatches** keyed by **`(modality, task)` source ID** (one
synchronized source choice per optimizer step across ranks and accumulation
microbatches) so all 6 scientific tasks (causal LM, quantile forecast,
multi-label classification, scalar regression) and optional text co-training
train in one run with their native heads/losses and without missing-key padding
or dummy targets. Keep legacy SCITS sample-level mixing unchanged.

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

Report every `(modality, task)` source in its own native units: token-weighted
text NLL and task accuracy/quality for language-output tasks, quantile/CRPS loss
by valid target counts for SCITS forecasting, mAP / macro-F1 / BCE for
BigEarthNet multi-label classification, Pearson *r* / MSE for DREAM expression
regression, plus explicit counts/errors. Do not average unrelated raw losses
into a universal score.

Add **Token-level Modality Alignment (TMA)**
([arXiv:2610.16135](https://arxiv.org/abs/2610.16135)) as a **supporting
diagnostic** on the language-output tasks measuring alignment/attention between
non-text modality tokens and response tokens. Interpret TMA as supporting
evidence about changes in alignment, not as proof that a representation was
erased or suppressed. Do **not** add OmniCatalyst self-captioning mitigations,
since free-form captioning is ill-defined for many scientific modalities.

Use offline full-checkpoint evaluation initially, particularly for FSDP (never a
rank-0-only forward through a sharded live model). Missing task results or
nonfinite losses must mark the run incomplete. Evaluate identical subsets across
checkpoints, including zero-training-weight sources.

**Gate:** independently aggregated results match evaluator output; baseline
frozen text predictions are invariant under unchanged tokenizer/routing; every
checkpoint produces the full evaluation matrix plus TMA logs.

### P3. Matched-task interference, adaptive balancing, merging, and scale check

1. **Single-task specialists** at `1B` (and selected `7B` / `32B+` checkpoints)
   for all **6 `(modality, task)` sources** across the declared freeze regimes,
   establishing the same-scale specialist reference for every scientific task.
   Also train **within-modality 2-task baselines** (image text+class, TS
   text+forecast, DNA text+expression) to separate within-modality text-vs.-
   prediction interference from cross-modality interference.
2. **Static joint mixture sweeps** (`1B`):
   - within-modality language-vs.-prediction sweeps (`0, 0.25, 0.5, 0.75, 1`),
   - cross-modality pairwise sweeps on language-output tasks and on
     structured/numerical tasks,
   - full **6-task joint mixtures** across all three modalities (with and
     without a base-language co-training source).
3. **Adaptive-loss joint training** (`1B`, then `7B` and `32B+`): dynamic
   per-task loss balancing across all 6 `(modality, task)` sources (e.g.,
   M2-Omni-style adaptive weighting or AMD-style adaptive mutual distillation)
   using the **exact same fixed source schedule** as static joint training.
4. **Merged specialists** (`1B`, then `7B` and `32B+`): maximally frozen
   projector/head assembly as a sanity check; **shared-LoRA specialist merging**
   (combining the 6 single-task specialists — and comparing against merging the
   3 single-modality 2-task specialists — while retaining modality-specific
   encoders/projectors and task heads) as the primary merge baseline, with full
   specialist + merge-tuning cost accounted for.
5. **Decisive scale check (`7B` and `32B+`):** repeat the preselected 6-task
   specialist / static-joint / adaptive-joint / merged-specialist comparison at
   7B and 32B+ (shared LoRA) and compare the **gap to each model's own
   same-scale single-task specialist** on all 6 scientific tasks plus language.

**Headline figure and analysis:** extend the plotting/analysis workflow to show,
for **each of the 6 scientific tasks** (3 language-output, 3 structured/numerical)
and for **base language**, the gap between each same-scale single-task
specialist and (a) static joint training, (b) adaptive-loss joint training, and
(c) merged specialists—at both **matched exposure** and **matched compute**,
with confidence intervals, TMA diagnostics, and scale curves across `1B`, `7B`,
and `32B+`.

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
