# Omnimodal matched-task interference, joint training, and merging

## Scope, core question, and decision criteria

Starting from one base language model and
training on crystal-structure, time-series, and DNA tasks alongside general
language retention. This document is a plan for "Part 1". "Part 2": Sequential acquisition, experience
replay, and other native scientific generation are deferred to
[Part 2: Sequential acquisition, replay, and native generation](./omnimodal_sequential_replay_plan.md)
(P4–P6).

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
  - **Time series:** TS -> language QA and TS -> numerical quantile forecasting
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
| Sweep | [SCITS launcher](../../applications/timeseries/launch_scits_task_mixture.py), [catalog](../../experiments/LLM_timeseries_scaling.yaml), [weighted presets](../../src/conf/data/scits_task_mixture.yaml) | General modality/task axes, scientific dataset manifests, exposure and compute accounting, adaptive-loss and merge runners |
| Input model | [UnifiedTransformer](../../src/model.py) has separate encoders/projectors and an HF language backbone; SCITS already has a lightweight quantile head | A tested common OLMo configuration for crystal-structure + text generation, time series, and DNA. ALM ([Edamadaka et al., 2026](#ref-edamadaka2026)) uses a Qwen3 LLM ([Yang et al., 2025](#ref-yang2025)) and MatterGen diffusion decoder ([Zeni et al., 2025](#ref-zeni2025)); compatibility with the shared OLMo/PRISM training and merging setup is unestablished. Define compatible routes, generation heads/decoders, prompts, metrics, and freeze policies before sweeps |
| Training data | [MultiWebDataset](../../src/data/multi_webdataset.py) provides weighted source sampling and distributed shard discovery | Pipeline binds one modality per instance; modality-aware wrapper requires one modality and supports neither DNA nor pure text |
| Other data path | [StreamingMultimodalDataset](../../src/data/multimodal.py) already processes DNA/BioReason and text | Reuse these transforms without duplicating a second DNA implementation; connect to controlled source sampling and manifests |
| Batching | [MultimodalCollator](../../src/data/collate.py) handles common tensor shapes and optional numerical targets | Generic heterogeneous examples are unsafe: ordinary keys come from the first example and are indexed in every example |
| Evaluation | [Per-task validation](../../src/training/validation.py), [SCITS checkpoint evaluator](../../applications/timeseries/eval_task_val_loss.py) | Validation decoding is hardcoded to time series; trainer per-source evaluation is time-series-only and skipped under FSDP; TMA diagnostic not yet integrated |
| Checkpoints | [Distributed checkpoint code](../../src/training/distributed.py) saves weights, optimizer/scheduler, and data-progress metadata | Tokenizer/source fingerprints, clean LoRA/specialist export for merging, and validated FSDP checkpoint evaluation at 7B and 32B+ |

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
structure/text generation routes and a text-only causal LM stream.

Use **homogeneous microbatches** keyed by **`(modality, task)` source ID** (one
synchronized source choice per optimizer step across ranks and accumulation
microbatches) so all 6 scientific tasks (crystal-structure generation, text
generation/understanding, SCITS QA, quantile forecasting, DNA QA, and DNA
expression regression) and optional text co-training train in one run with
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

Report every `(modality, task)` source in its own native units: task-appropriate
text-generation/understanding metrics for ALM Core, predeclared crystal
validity/composition/structure metrics for ALM Gen, quantile/CRPS loss by valid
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
