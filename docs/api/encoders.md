# Encoders API

The input side: one encoder per modality, each turning a raw scientific input
into tokens the backbone can consume.

Source: [`src/encoders/`](../../src/encoders/)

Full signatures and per-argument documentation live in the docstrings. This page
is the orientation layer — what each encoder wraps and what it emits.

## The contract

Every encoder subclasses `ModalityEncoder` (`src/encoders/base.py`) and
implements `forward(inputs) -> (B, T, output_dim)`. Two other members matter:

- **`output_dim`** — the encoder's native feature width, set in `__init__`.
  It is *not* the model's `d_model`; a projector bridges the two (see
  [model.md](model.md)).
- **`tokens_per_instance()`** — how many tokens this modality contributes per
  instance, used by the interleaving logic. Defaults to `1`; override it for
  encoders that emit several tokens per instance, such as time-series patches.
- **`_last_pad_mask`** — encoders that right-pad variable-length output may set
  this to a bool `(B, T)` mask where `True` marks padding.

## The encoders

| Modality | Class | Wraps | Input → output |
|----------|-------|-------|----------------|
| Text | `TextEncoder` | SmolLM2-360M-Instruct (configurable) | `(B, T_text)` token ids → `(B, T_text, d_text)` |
| Image | `ImageEncoder` | SigLIP2 `google/siglip2-base-patch16-224` | `(B, 3, H, W)` → `(B, T_patches, d_img)` |
| Table | `TableEncoder` | TAPAS `google/tapas-base` | DataFrame or dict of lists → `(B, T_table, d_table)` |
| Time series | `TimeSeriesEncoder` | Moirai / TimeOmni / linear | `(B, T_ts, num_vars)` → `(B, T, d_ts)` |
| Geometry | `GeometryEncoder` | Walrus `polymathic-ai/walrus` | point cloud / physical field → `(B, T, d_geo)` |
| Graph | `GraphEncoder` | GraphMAE2 with a GAT backbone | node features + `edge_index` → `(B, N, d_graph)` |
| Crystal graph | `CrystalGraphTokenEncoder` | Periodic message passing (no pretrained weights) | packed atoms + `edge_index`/`edge_distance` → `(B, num_tokens, hidden_dim)` |
| DNA | `DNAEncoder` | Nucleotide Transformer / Evo2 | `(B, T)` token ids → `(B, T, d_dna)` |

All eight are re-exported from `src.encoders`.

### Cached OrbV3 features (experimental)

`src.encoders.orb.CachedOrbV3Encoder` batches already-computed per-atom
features, truncates each structure to its configured `max_atoms`, and provides
`_last_pad_mask` for the resulting padding. It is intended for the
256-dimensional `node_features` from ALM's frozen
`orb_v3_direct_20_omat` encoder. It does not load Orb, verify feature
provenance, or generate embeddings from structures. An opt-in `crystal`
modality connects cached features to an interleaved model and its projector;
the data pipeline does not yet produce those features. Each sample supplies
one `(N, 256)` tensor (or `(0, 256)` for no crystal). The collators keep
these tensors ragged, and each nonempty tensor needs one adjacent
`<crystal_start><crystal_end>` marker pair in the text. Valid atoms are
spliced without padding; at most `max_crystal_atoms` (default 1792) are kept.
Crystal projectors support per-token normalization modes only, so padding
cannot affect normalization. Non-interleaved crystal input is not supported.

For offline caching, `applications/material_science/cache_orbv3_shard.py` takes
one staged source-record tar, an explicit input-structure field
(`cif_structure`, `atoms`, or `input_atoms_struct`), and the Orb checkpoint.
It writes a keyed `.npy` feature tar and a manifest with source, output and
checkpoint hashes. The tool requires `orb-models==0.5.5` and the public
[`orb-v3-direct-20-omat-20250404.ckpt`](https://orbitalmaterials-public-models.s3.us-west-1.amazonaws.com/forcefields/orb-v3/orb-v3-direct-20-omat-20250404.ckpt)
checkpoint whose SHA-256 is
`5b8dcf334f0bd47a9a84b62f07cee1f819e2293cb665fe423213b23b5f9c3c49`.
For Edit examples, select `input_atoms_struct`, not the target `atoms_struct`.
The output is not yet connected to a training dataset; a failed run leaves an
`.incomplete` directory and does not publish a completed cache.
The opt-in `--exclude-empty-cif` omits empty CIF strings and records their
sample keys and reason in the manifest; other invalid structures still fail.

```bash
python applications/material_science/cache_orbv3_shard.py \
  --source /path/to/atomtxt/train/shard-000000.tar \
  --output /path/to/new-cache-directory --field input_atoms_struct \
  --checkpoint /path/to/orb-v3-direct-20-omat-20250404.ckpt --device cpu
```

CPU inference has been checked against direct OrbV3 inference. On Aurora XPU,
the tool loads the checkpoint on CPU and builds neighbor graphs on CPU before
moving the graphs and model to XPU; this avoids Orb 0.5.5's CUDA-only device
initialization and preserves the CPU neighbor selection when distances tie.
For 24 staged structures (eight each from Edit, CIF, and narrative sources),
XPU output matched CPU output within `rtol=2e-4, atol=2e-4` (largest absolute
difference `1.12e-4`); this is not a full-dataset or performance validation.
The manifest records both model and graph devices. Features are generated for
the complete structure and the model-side atom cap is applied afterward, as in
ALM's offline cache path.

`src.data.alm_cached_shard.iter_cached_shard` pairs these features with their
source records. It requires the expected input-structure field and checkpoint
hash, verifies both shard hashes before yielding, and checks keys, feature
shapes, and manifest counts while iterating. It is a shard-level primitive,
not yet a task formatter, distributed sampler, or complete training dataset.
`src.data.alm_tasks.format_alm_describe` separately formats a single LLM4Mat
structure-description record with assistant-only labels. It requires the
model's atom cap and merged-length limit and rejects oversized examples rather
than truncating them. Two staged CIF records were formatted and spliced on XPU
using real OrbV3 features and a tiny text encoder; projector backward passed,
but those smokes did not test the real OLMo backbone. Source filtering, split
policy, sampling, and trainer integration remain open.
`src.data.alm_tasks.format_alm_property` formats an explicitly selected numeric
LLM4Mat property as an ALM-style JSON answer. The caller must choose properties
valid for each source and handle missing or invalid values; this formatter does
not select tasks or establish split hygiene. Two staged property records also
passed the real-Orb, tiny-text-encoder XPU splice and projector-backward smoke
test.

`src.data.alm_dataset.CachedALMLLM4MatDataset` connects explicitly supplied
source/cache pairs to either description or one selected numeric-property
formatter. It assigns whole shards disjointly across ranks and DataLoader
workers, requiring the same ordered shard list and worker count on every rank
and at least one shard per rank/worker. Invalid records fail with their shard
and key; they are not silently filtered. Manifest totals are checked when each
shard is fully consumed. A one-record subset passed dataset, collation, and
pretrained OLMo/Orb forward/backward on XPU.

The caller must supply filtered inputs, compatible property choices, clean
splits and coordinated rank step counts. Shard sizes can differ, and this
finite dataset does not provide weighted sampling, resume, epoch reshuffling,
or trainer integration.

The separate text-only `format_alm_camel` and `format_alm_arxiv` helpers encode
ALM instruction examples with assistant-only ChatML labels and reject
overlength examples. They do not filter reasoning traces or define Tulu 3
formatting, and are not yet connected to a trainer. One staged record from each
passed an XPU text-only splice and projector-backward smoke test with a tiny
frozen text encoder, not the OLMo backbone.

On Aurora job `9234805`, one staged LLM4Mat record with real OrbV3 features
also passed description and numeric-property forward/backward checks through
the frozen pretrained OLMo-1B-0724 backbone (snapshot
`d7cbab742d80589e714b1a2d7f838dcd21cbe143`). The merged labels matched the
formatted assistant-only labels, cross-entropy matched an independent
calculation, and crystal-projector gradients were finite and nonzero. This
single-record check uses the default embedding resize behavior, not a chosen
embedding-initialization or trainability policy. It does not validate
sampling, convergence, multiple devices, or the Edit decoder.

`src.data.alm_tasks.format_alm_edit_prompt` formats a staged Edit record as
prompt-only ChatML with eight atom readout tokens and, when present, cached
input-crystal features. It rejects missing or mismatched input markers and
features, invalid special tokens, and excessive merged lengths. The caller
must verify feature provenance, for example using `iter_cached_shard` with
`structure_field="input_atoms_struct"`; matching atom counts alone do not prove
the features came from the input rather than the target. Diffusion targets,
geometry validation, dataset integration, and any auxiliary text loss are
separate and not implemented by this formatter. The first 100 staged records
from each of the seven training buckets were formatted with synthetic features;
this is not full-dataset or decoder validation.

`src.data.alm_tasks.prepare_alm_edit_target` converts a target `atoms_struct`
into wrapped float32 fractional coordinates, a float32 cell, and atomic numbers,
applying ALM Stage 3's geometry filter. Invalid targets raise rather than being
silently dropped, so filtering must happen before training. On the first 500
staged rows of each Edit bucket, its accept/reject decisions matched upstream
on all 3,500 rows (40 rejected), with periodic fractional-coordinate
differences of at most `1.2e-7`. MatterGen lattice symmetrization and batching
remain the decoder's responsibility.

`src.data.alm_dataset.ALMEditDataset` combines these for whole, rank- and
worker-partitioned shards. Each pair is a source shard with either a verified
`input_atoms_struct` cache or `None`; source-only shards yield an empty
`(0, 256)` crystal so they can be batched with input-structure buckets. Samples
contain prompt-only `text`, `crystal`, and a `crystal_target` mapping, which
`MultimodalCollator` passes through as a list. There are no `text_labels`.
Invalid targets are skipped only when `skip_invalid_targets=True`; other
invalid records raise with their shard and key. Source-only shards are not
checked against the bucket manifest's sample counts.

A full scan of the staged Edit buckets found that every `atomtxt`, `polymorph`,
and `doping` record has an input structure and every `describe`, `csp`, `ood`,
and `app` record has none. The `<atoms>` marker matched input presence in all
records. Training targets rejected by the geometry filter were: describe
9,674/1,352,176; csp 9,674/1,352,176; ood 9,664/1,350,711; app 135/20,000;
atomtxt 1,263/269,608; polymorph 616/545,145; doping 28,126/1,000,000. The
identical describe and csp counts suggest shared target structures, which must
be considered for leakage and weighting.

On Aurora job `9234857`, OrbV3 input caches were written for every staged
`atomtxt`, `polymorph`, and `doping` train and eval shard (185 shards) under
`/flare/ModCon/pemami/data/webdataset/alm-orbv3-cache/generation`. Each took
roughly one minute per 10,000 structures on one XPU device. Reading every shard
through `iter_cached_shard` passed hash, key, shape, atom-count, and manifest
checks for 1,815,752 cached inputs. One `atomtxt` train input
(`atomtxt/train/shard-000005`, key `000000052936`) has two coincident atoms;
OrbV3 returns non-finite features for it on both CPU and XPU. That shard was
rebuilt with `--exclude-nonfinite`, which lists the key and reason in the
manifest's `excluded` entries, and the reader skips exactly those keys. The
writer still fails a shard on non-finite features unless exclusion is requested.

### Staged ALM dedup and split audit

A light dedup and train/eval overlap sweep across all 12 staged buckets under
`/flare/ModCon/pemami/data/webdataset/alm-complete` established the split
and dedup rules (reasoning traces are retained):

- **`understanding/describe` vs `understanding/property_apps`:** all four
  splits (`train` 1,955,857; `validation` 238,754; `test` 239,077;
  `unspecified` 1,453,493) are byte-identical across both directories. Use
  `understanding/describe` as the single canonical copy and route to
  description or property formatting without double counting.
- **`understanding/{camel,arxiv,mascqa}`:** zero train/validation overlap in
  all three (`camel` 39,500/500; `arxiv` 1,796,411/500; `mascqa` 519/131).
  Within-train exact duplicates to drop in light dedup: `camel` 17, `arxiv`
  334, `mascqa` 0 (1 duplicate in `mascqa/validation`).
- **`understanding/describe`:** keep LLM4Mat-Bench's official `train` /
  `validation` / `test` splits across its 10 sub-datasets (template-generated
  Robocrystallographer descriptions account for 51,774 repeated descriptions in
  train and 10,408 shared with validation; dedup within train by exact record
  key/CIF). For GPT-Narratives (`unspecified`: 1,453,493 rows across `oqmd`,
  `aflow2`, `mp_3d_2020`, `dft_3d`), deterministically hold out 500 hash-selected
  rows per source parquet (2,000 total) for eval and use the remainder for train.
- **`generation/*` (ALM Edit):** **all 500 `eval` rows in `app`, `atomtxt`,
  `doping`, `ood`, and `polymorph` have exact `row_id` matches inside their
  corresponding `train` split (`500/500`).** Exclude every `eval` `row_id` (and
  its target structure fingerprint) from `train` so eval is genuinely held out.
  Within-train duplicate `row_id`s to drop: `doping` 1,937/1,000,000 and
  `polymorph` 1,716/545,145 (0 in the other five buckets). `csp` and `describe`
  have no upstream eval split and share 100% of their 1,337,956 unique target
  structures (which also contain 100% of `ood`'s 1,336,509 targets); hold out a
  deterministic 500-structure eval set for `csp`/`describe` and exclude both
  that set and `ood/eval` targets from `csp`, `describe`, and `ood` training.
  Skip invalid-geometry Edit targets (`skip_invalid_targets=True`).

After producing a verified cache for an LLM4Mat shard, repeat the check on XPU:

```bash
python -m applications.material_science.smoke_alm_olmo \
  --source /path/to/source.tar --cache /path/to/cache \
  --orb-sha256 CHECKPOINT_SHA256 --backbone /path/to/olmo-snapshot \
  --property Ef_per_atom
```

Choose a property present in the first record; the script exhausts the shard
reader to verify its final counts before running either task.

## Time series has three backends

`TimeSeriesEncoder` is the one encoder with a mode switch, selected by
`encoder_type`:

| `encoder_type` | Behavior |
|----------------|----------|
| `moirai` (default) | Salesforce Moirai via Hugging Face. Emits one token per patch. |
| `timeomni` | TimeOmni-style dynamic patch embedding. Accepts a ragged list of `(T_i, num_vars)` tensors as well as a padded tensor, and pads token counts across the batch. |
| `linear` | Plain linear projection of each variate to `d_ts`. No pretrained weights. |

One sharp edge, stated in the source: **choose a patch size that divides the
maximum length.** Otherwise, in interleaved mode a patch can span two series
instances and the model learns artifacts at the boundary.

## Optional dependencies

`GraphEncoder` needs PyTorch Geometric; `GeometryEncoder` needs Walrus. Neither
is in the base install.

Importing `src.encoders` always succeeds — both modules swallow their own
`ImportError` at module scope so the package stays importable without the extras.
The loud failure comes later, from `require_modality_deps()` inside each
`__init__`, which raises with an install hint at the point you actually try to
construct the encoder.

`GeometryEncoder` has one escape hatch: with `WALRUS_FALLBACK=1` set, a missing
Walrus install falls back to `FallbackGeometryEncoder`, a flatten-then-linear
stub. It exists so throughput sweeps stay runnable on broken installs and it
logs a warning when used. **Its features are meaningless** — never use it for a
real run.

On Aurora, never let pip resolve the PyG C++ extensions from PyPI; see
[CONTRIBUTING.md](../../CONTRIBUTING.md) for the install procedure.

## See also

- [model.md](model.md) — how encoder output reaches the backbone
- [modules.md](modules.md) — the projectors that bridge `output_dim` to `d_model`
