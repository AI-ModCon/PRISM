# Part 2: Sequential modality acquisition, experience replay, and native generation (P4–P6)

## Scope and entry criteria

This document is the follow-on plan to
[Part 1: Omnimodal matched-task interference, joint training, and merging](./omnimodal_joint_interference_plan.md)
(P0–P3). It covers sequential modality acquisition (P4), bounded experience
replay (P5), and optional scientific native-output qualification (P6). This is a
plan, not an implemented harness or evidence of Aurora readiness.

**Entry criteria — proceed to Part 2 only when at least one condition holds:**

1. **Empirical trigger from Part 1:** a material gap to any same-scale
   scientific task specialist (language-output or structured/numerical) or to
   language-retention margins survives **assembled 2-task frozen-LLM
   connectors**, exposure-matched static/adaptive-loss joint training, and
   shared-LoRA specialist merging at the `32B+` backbone tier in Part 1
   (identifying a concrete interference failure worth investigating under
   sequential regimes), **or**
2. **Operational constraint:** modalities arrive sequentially over time and all
   training corpora cannot be co-trained simultaneously.

Do not commit to a specific modality-ordering curriculum hypothesis (such as
feature-distance ordering) before P4 establishes that sequential training
produces meaningful forgetting relative to Part 1's joint and merge baselines.

As in Part 1, stick to datasets **without reasoning traces**, treat synthetic
corruption / informative-missingness stress tests as out of scope, and use
**Token-level Modality Alignment (TMA)** strictly as a supporting alignment
diagnostic (without OmniCatalyst self-captioning).

## Prerequisites inherited from Part 1

Part 2 reuses the validated infrastructure and baselines from Part 1:

- **P0–P2 infrastructure:** study catalogs, OLMo presets (`1B`, `7B`, `32B+`),
  homogeneous-microbatch mixed-source loader, generalized retention evaluator
  with offline FSDP checkpoint evaluation, and TMA logging.
- **Freeze regimes:** maximally frozen (negative control), **LoRA-adapted LLM**
  (primary shared-backbone regime), and fully unfrozen.
- **Reference comparators from P3:** direct encoder-to-head (no-LLM) baselines
  for the 3 structured/numerical tasks, same-scale single-task PRISM specialists
  across all 6 `(modality, task)` sources, within-modality 2-task baselines,
  **assembled 2-task frozen-LLM connectors**, static joint training,
  adaptive-loss joint training, and merged shared-LoRA specialists (under
  matched routing). Sequential and replay results in P4/P5 must be reported
  directly against these P3 references, not in isolation.

## P4. Sequential acquisition and stage lineage

### Stage orchestration and model transitions

Implement a thin stage orchestrator over the existing Aurora launcher:
`base text -> image -> time series -> DNA`, then reverse and selected alternate
orders once baseline sequential forgetting is confirmed. Each modality stage
trains on **both** of that modality's Part 1 tasks (language-output +
structured/numerical prediction):

- **Stage 0 (Base text):** released base checkpoint (language-retention baseline
  and stage-0 text replay pool).
- **Stage 1 (Image):** `BigEarthNet.txt` description + `BigEarthNet v1.0`
  19-class multi-label classification.
- **Stage 2 (Time series):** `SCITS` language QA + `SCITS` numerical quantile
  forecasting.
- **Stage 3 (DNA):** `BioReason/KEGG` language QA + `DREAM` scalar expression
  regression.

If Part 1 shows strong within-modality interference between language and
structured/numerical tasks, also run a targeted **task-sequential** check
(acquiring a modality's two tasks in separate stages). Start each curriculum
replicate from the exact same pinned base checkpoint.

- Each stage adds only the new modality's independently initialized modules
  (encoder, projector, and lightweight task head(s)) while preserving every
  previously acquired encoder, projector, and task head.
- Rebuild the model at stage boundaries **before** distributed wrapping; do not
  mutate a wrapped `ModuleDict` in place.
- Prefer stable tokenizer IDs registered for the complete planned modality set
  at initialization, with inactive routes blocked. Measure both the original
  base checkpoint and this token-augmented baseline, since added vocabulary can
  change text softmax normalization even when old weights are frozen. Save the
  tokenizer contract with every checkpoint.
- Use weight-only resume with a declared fresh optimizer/scheduler at each stage
  boundary as the first protocol. Within-stage restart restores training,
  sampler, and replay state.
- Extend checkpoint loading with an explicit allowlist of new-module keys:
  missing old weights, unexpected keys, or changed old tokenizer IDs must be
  hard errors. Never use a permissive `strict=False` warning as proof of a valid
  transition.

### Forgetting and backward-transfer protocol

Evaluate **all 6 `(modality, task)` sources** (3 language-output, 3
structured/numerical) plus **base language** before and after every stage (using
fixed stage-end checkpoints as the primary protocol, with validation-selected
checkpoints reported separately):

- Index `t` over individual `(modality, task)` pairs (and base language), not
  collapsed modality averages, so forgetting on a structured/numerical scientific
  task (e.g., SCITS forecasting, BigEarthNet mAP/F1, DREAM Pearson *r*/MSE) is
  never hidden behind text NLL.
- For higher-is-better task score `R[s,t]`, report:
  - `forgetting[s,t] = max(R[u,t] for acquired stages u < s) - R[s,t]`
  - backward transfer `R[s,t] - R[t,t]` when acquisition stages are indexed by
    task or stage.
- For lower-is-better losses (NLL, quantile/CRPS, BCE, MSE), report
  corresponding loss increases in native units.
- Report language retention relative to stage 0 (base checkpoint) and keep
  unacquired-task / forward-transfer scores separate from forgetting.
- Include TMA logs on the language-output tasks alongside native task metrics
  as supporting alignment diagnostics.

**Gate:** stage loading preserves all old tensors bit-for-bit (including
previously acquired lightweight task heads); interrupted and resumed runs
reproduce the declared `(modality, task)` source schedule and stage lineage;
evaluation produces a complete stage-by-`(modality, task)` retention table
compared against Part 1's single-task specialist, joint, and merged baselines.

## P5. Bounded experience replay

### Policies: separate admission/eviction from sampling

Compare replay policies at matched per-stage training budgets against both
no-replay (P4) and Part 1's joint/merge references:

1. **No replay** (P4 sequential baseline).
2. **Cumulative all-seen-data mixing:** unbounded-memory reference (not a
   bounded buffer).
3. **Fixed-budget global reservoir** over unique eligible training examples.
4. **Fixed-budget `(modality, task)`-stratified reservoirs** with an explicit
   text retention floor — stratified per `(modality, task)` source (all 6
   scientific tasks + base text), not only by modality, so a high-volume
   language source within a modality cannot crowd out its paired
   structured/numerical prediction task.
5. **Later:** loss- or forgetting-aware sampling / prioritized admission, only
   after the uniform baselines work.

### Buffer mechanics, budgets, and provenance

- Start with **raw-data replay** via stable example references plus
  preprocessing fingerprints. Admit each unique stream example once, not each
  replacement-sampled repeat.
- Stage 0 contributes the versioned, stratified general + scientific text
  pretraining proxy (matching the OLMo checkpoint's provenance where available);
  each completed modality stage contributes its eligible training examples from
  **both** of its `(modality, task)` sources. Held-out validation/test examples
  and future-stage data must never enter the buffer.
- During a stage, draw from current-stage data with probability `1 - rho` and
  prior replay with probability `rho`; initially sweep `rho = 0, 0.1, 0.25, 0.5`.
- Use a **total byte budget** (with reported example counts) plus a secondary
  example-budget comparison, since multimodal samples differ greatly in size.
  Define explicitly how text-floor and per-`(modality, task)` stratum quotas
  adjust as new stages arrive. Report underlying raw-corpus storage
  dependencies rather than calling manifest size the memory cost.
- Persist buffer membership, unique examples seen, reservoir counters, RNG,
  source schedule/cursors, stage ID, parent checkpoint, data revision, and
  topology. Require the same topology for exact initial replay/resume
  guarantees.
- Treat feature replay only as an optional frozen-encoder optimization—never
  interchangeable with raw replay when encoders are updated and cached features
  become stale.

**Gate:** capacity, uniqueness, and stratum unit tests pass; held-out and
future-stage examples are excluded; resume reproduces buffer membership and
draws; all policies receive matched stage training budgets and complete
stage-by-task retention evaluation.

## P6. Optional native generation qualification (follow-on track)

Heavy native scientific generation (diffusion/sequence decoders) is decoupled
from Part 1 so multi-task understanding/prediction interference, merging, and
scale are not gated on unsupported generative decoders.

### Current image and DNA generation status

- **Image generation exists in code** ([image decoder workflow](../modalities/image_decoder.md)
  with OmniGen2 backend and DOCCI connector/diffusion training), but is not a
  qualified scientific-image generative task in the OLMo omnimodal setting
  (existing evidence uses a separate image environment and a Qwen parent).
- **DNA generation is missing as a native output route:** no `dna` decoder is
  registered, and the Nucleotide Transformer in
  [src/encoders/dna.py](../../src/encoders/dna.py) is loaded as a masked
  language model rather than a pretrained causal sequence decoder.
- **Time-series native output exists** in the
  [OLMo SCITS forecast preset](../../src/conf/model/prism_olmo1b_intern_s2_397b_ts_forecast.yaml)
  via a randomly initialized quantile head (not a pretrained generator).

### Scientific native-output dataset candidates

| Modality | Candidate and source | Native-output task and qualification notes |
| --- | --- | --- |
| Scientific image | [Allen Cell label-free fluorescence prediction](https://github.com/AllenCellModeling/pytorch_fnet) | Transmitted-light -> fluorescence is a genuine paired scientific image-output problem. Start with a declared 2D slice/crop pilot (original task is 3D; PRISM's current image route is 2D RGB) |
| Scientific image | [BBBC021](https://bbbc.broadinstitute.org/BBBC021) | Condition -> microscopy image or held-out-channel prediction from the same field of view (13,200 FOVs, 3 channels). Preserve channel identity/intensity; split by plates/experimental groups |
| Scientific image | [JUMP Cell Painting](https://github.com/jump-cellpainting/datasets) | Perturbation-conditioned image distributions or channel completion on a bounded plate subset. Use distributional evaluation and held-out perturbations/batches (not pixel-aligned before/after pairs) |
| DNA | [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) | Held-out sequence continuation or infilling on nonpathogenic model-organism records (e.g., yeast). Version accessions; split by homology/locus and keep overlapping windows and reverse complements together |
| DNA | [Random Promoter DREAM Challenge](https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022), [processed data](https://zenodo.org/records/10633252) | Derived expression-bin -> promoter sequence inverse-design task (later stage; predictive sequence -> expression regression is already in Part 1). Measure likelihood, diversity, and an independent held-out expression predictor (noting predictor scores are not wet-lab validation) |

**Pretrained DNA generator caveat:** [Evo 2](https://github.com/ArcInstitute/evo2)
specifies a CUDA stack (with FP8 / Transformer Engine / Hopper requirements for
several sizes). Do not assume Aurora XPU compatibility or install it into the
existing XPU environment; any pretrained DNA decoder requires a separate device
qualification gate, conditioning bridge, and offline checkpoint provenance. A
small randomly initialized DNA decoder is a valid first baseline.

### Integration and qualification rules

- Integrate one scientific image-output task through the existing
  readout/bridge/decoder interfaces and checkpoint provenance checks.
- **Zero-initialize output projections** on conditioning bridges or
  cross-attention adapters attached to pretrained generators so base generator
  behavior is preserved at step 0. Keep pretrained generator weights frozen by
  default; unfreezing a pretrained generator is a separate ablation.
- Require **conditioning-dependence tests** (correct, shuffled, and missing
  PRISM conditioning), finite optimization, and freeze audits. Prevent target
  images from entering conditioning and target DNA spans from entering input
  features (except declared teacher-forced decoder inputs).
- Report task-appropriate metrics in native units: reconstruction/channel or
  distributional metrics for scientific images (not natural-image FID alone),
  and per-nucleotide likelihood, validity, diversity, and train-set similarity
  for DNA.
- Compare against a simple task-native reference model before integrating into
  multi-modality or sequential runs.

## Focused validation and delivery order

Use existing tests (`tests/test_native_checkpoint_resume.py`,
`tests/test_decoder_ckpt_compat.py`, and image/decoder tests) and add focused
tests for strict allowlisted stage transitions, replay buffer
capacity/uniqueness/stratum/resume invariants, forgetting-table aggregation, and
conditioning-dependence checks.

Implementation PR order: **P4 sequential acquisition -> P5 bounded replay -> P6
qualified native generation** (each scaled across `1B -> 7B -> 32B+` only after
passing single-node Aurora DDP and FSDP checkpoint/evaluation gates).
