# Experimental MatterGen on Aurora XPU

This is a feasibility prototype, **not an integrated training backend**. Apply
`mattergen_xpu.patch` after the ALM steering patch to MatterGen commit
`a245cf2b7538eea6d873e6430b0e30c56d26c60e`. The tested ALM commit is
`0f627bff14e3413c868c63018548bcb548a2f8a0`; its
`external/mattergen_alm_steering.patch` has SHA-256
`d30fd12835ca7e55429c05ce70dc7018c6cf48c12dd2b42b9e650bbd62952b07`.

On XPU the patch replaces the scatter calls with base PyG operations and
integer CSR sums with a cumulative-sum difference. Unsupported scatter
reductions and CSR/COO forms explicitly raise. Non-XPU scatter operations
retain `torch_scatter`.
GemNet sparse adjacency construction stays on CPU via `torch_sparse`, and
indices return to the original device. These CPU transfers may be costly.
The [ALCF PyG guide](https://docs.alcf.anl.gov/aurora/data-science/frameworks/pyg/)
describes the optional extensions' CPU-only support on Aurora.

## Setup and checks

Use an isolated dependency directory; do not replace Aurora's PyTorch or
install CUDA wheels. With existing checkouts and a Python environment that
inherits Aurora frameworks and contains PyG 2.7, set `PRISM`, `ALM`,
`MATTERGEN`, `PYTHON` and `DEPS` to their paths. Apply both patches to a clean
MatterGen checkout:

```bash
git -C "$MATTERGEN" apply --check "$ALM/external/mattergen_alm_steering.patch"
git -C "$MATTERGEN" apply "$ALM/external/mattergen_alm_steering.patch"
git -C "$MATTERGEN" apply --check "$PRISM/applications/material_science/mattergen_xpu/mattergen_xpu.patch"
git -C "$MATTERGEN" apply "$PRISM/applications/material_science/mattergen_xpu/mattergen_xpu.patch"

"$PYTHON" -m pip install --no-deps --only-binary=:all: --target "$DEPS" \
  -f 'https://data.pyg.org/whl/torch-2.10.0+cpu.html' \
  'torch-scatter==2.1.2+pt210cpu' 'torch-sparse==0.6.18+pt210cpu'
"$PYTHON" -m pip install --no-deps --target "$DEPS" \
  'ase==3.30.0' 'pymatgen==2026.10.24' 'pymatgen-core==2026.12.15' \
  'monty==2026.10.21' 'emmet-core==0.88.4' 'spglib==2.8.0'
export PYTHONPATH="$DEPS:$MATTERGEN:$ALM/src/alm:$PYTHONPATH"
```

These are the packages installed for the test, not a complete standalone
environment specification. CPU wheel ABI compatibility must be checked
against the selected Aurora frameworks build. The test environment also used
the Aurora 26.26.0 oneAPI libraries and the matching HDF5 library on
`LD_LIBRARY_PATH`. On a compute node, run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PYTHON" -m pytest -q \
  "$PRISM/applications/material_science/mattergen_xpu/test_operations.py"
"$PYTHON" "$PRISM/applications/material_science/mattergen_xpu/csp_smoke.py" \
  --full-size /flare/ModCon/pemami/data/webdataset/alm-complete/generation/csp/train/shard-000000.tar
"$PYTHON" "$PRISM/applications/material_science/mattergen_xpu/csp_smoke.py" \
  --compare-cpu /flare/ModCon/pemami/data/webdataset/alm-complete/generation/csp/train/shard-000000.tar
"$PYTHON" "$PRISM/applications/material_science/mattergen_xpu/csp_smoke.py" \
  --full-size --train-init /flare/ModCon/pemami/data/webdataset/alm-complete/generation/csp/train/shard-000000.tar
```

On Aurora frameworks 26.26.0 / torch `2.10.0a0+git449b176`, 22 operation
tests passed, including CPU-reference comparisons, XPU gradients and GemNet
triplets with duplicate periodic edges. The full-width four-block smoke used
the first staged CSP crystal, producer-consumer bridge, timestep fusion and
position/cell diffusion loss; a finite nonzero gradient reached a synthetic
`(1, 136, 2048)` conditioning input. It limits neighbor count to 12 and cell
images per dimension to 3 rather than using the default graph limits. A
separate small-model test with
identical CPU-generated corruption compared CPU and XPU loss and input
gradients within `rtol=0.02, atol=1e-4` for loss and `rtol=0.1, atol=1e-8`
for gradients.
The CPU comparison emitted an `aten::layer_norm` autograd registration warning
from the Aurora stack; the single comparison does not rule out other errors.

By default the smoke uses random model weights, a deliberately nonzero bridge
projection, and IPA mode C to test connectivity. It does **not** run an LLM
or validate training convergence, generation, multi-device behavior or
performance. The upstream default zero producer projection plus IPA mode
A produced zero producer, mixin and input gradients in the two-block CSP
test. Run the smoke with `--upstream-init` to reproduce its deliberate failure.
With the zero producer projection and IPA mode C (`IPA_C_SCALE=0.001`),
`--train-init` produced a nonzero producer gradient on the first step and a
nonzero input gradient after one optimizer update; the observed full-width
input gradient was very small (maximum approximately `1.1e-12` in float32).
An exploratory `--ipa-scale 0.1` run yielded approximately `8.1e-10` after
one update on that same example.
This does not establish an effective training policy or mixed-precision
stability.
With a single interaction block and position/cell loss only, post-block IPA
does not reach those losses, so the small smoke uses two blocks.

## Released CSP backbone

The published ALM Edit CSP backbone at Hugging Face model revision
`2400b987372f50c2d61c3cc88a48cadda4e622b7` was also tested on job `9234805`.
Its `last.ckpt` SHA-256 is
`cfd81a894a7c0158bfe214d0edc0c82258be70c2642b587920ac525b77d89fe8`.
The checkpoint contains the CSP backbone, **not** the trained ALM Edit bridge;
the smoke adds a new randomly initialized bridge with OLMo-sized input.
All 281 checkpoint tensors loaded; only the 80 new adapter tensors and buffers
were missing. With a checkpoint, the smoke keeps the checkpoint's 50-neighbor
and 5-cell-image graph limits; the 12/3 limits apply only to random-weight
models.

On job `9234917`, with those limits, one staged eight-atom CSP example matched
between float32 CPU and XPU for seeds 1, 2, 3, and 23. The CPU and XPU graphs had
identical 400-edge sets, and losses differed by at most `1.9e-6`. The seed-23
loss was `0.0010287` and its maximum conditioning gradient `4.94e-8`, with the
nonzero smoke bridge and IPA mode C at 0.1. The CPU layer-norm autograd warning
still occurred.

An earlier run on job `9234805` used the 12/3 limits with this checkpoint.
It gave a much larger seed-23 loss (`3.119`), and seed 1 failed CPU/XPU
gradient parity. Recording the interaction graphs showed that the 12-neighbor
cap selected one different edge on CPU and XPU: coordinates differed by only
`2.4e-7`, so near-tied distances at the cutoff were truncated differently.
With the cap raised to 1000, seed 1 produced identical graphs and matched.
The divergence is therefore a discontinuity of capped neighbor selection, not an
XPU arithmetic error. The 50-neighbor cap still truncates these graphs, so
near-ties remain possible. Computing the graph once on a single device is
an option if bitwise-consistent graphs are required.

With a zero producer
projection and IPA mode C at 0.001, the initial conditioning gradient was zero,
and its maximum after one update was approximately `8.34e-12` (measured with
the earlier 12/3 limits). These are
single-example connectivity checks, not a training initialization decision.

To repeat with the released config and checkpoint in their original directory
layout:

```bash
"$PYTHON" "$PRISM/applications/material_science/mattergen_xpu/csp_smoke.py" \
  --full-size --compare-cpu --checkpoint-dir "$CSP_DIR" \
  --checkpoint-sha256 cfd81a894a7c0158bfe214d0edc0c82258be70c2642b587920ac525b77d89fe8 \
  /flare/ModCon/pemami/data/webdataset/alm-complete/generation/csp/train/shard-000000.tar
```

The trained ALM bridge, generation, mixed precision, and distributed training
remain unvalidated.

## OLMo-to-CSP Edit path

`edit_smoke.py` backpropagates one ALM Edit diffusion loss through the
complete path, using the first valid record from a staged source shard and, for
input-structure buckets, its verified OrbV3 cache. The path runs through
`ALMEditDataset`, the frozen OLMo-1B-0724 backbone with a trainable crystal
projector, and the post-splice `[atoms_i]` readout with 128 context states
(`(1, 136, 2048)`). It then calls the released CSP backbone's `calc_loss`, with
upstream lattice symmetrization and chemical-system strings. It uses the same
nonzero bridge and IPA mode C at 0.1 as the CSP smoke; this is a connectivity
check, not a chosen initialization or trainable set. It needs both the PRISM
and MatterGen import paths; on Aurora that environment was
`/flare/ModCon/pemami/prism-envs/py3.12` (PyG 2.7, transformers 4.57.6):

```bash
PYTHONPATH="$PRISM:$DEPS:$MATTERGEN:$ALM/src/alm" "$PYTHON" \
  "$PRISM/applications/material_science/mattergen_xpu/edit_smoke.py" \
  --source "$SHARD" [--cache "$ORB_CACHE"] --orb-sha256 "$ORB_SHA256" \
  --backbone "$OLMO_SNAPSHOT" --csp-dir "$CSP_DIR" --csp-sha256 "$CSP_SHA256"
```

On Aurora job `9234917`, with the checkpoint's graph limits, the first record
of each tested bucket produced a finite loss, nonzero bridge gradients, and no
gradients in the frozen backbone. Peak XPU memory was at most 3.5 GB at
microbatch 1. The input-structure buckets also produced nonzero
crystal-projector gradients:

| Bucket (split) | Input / target atoms | Merged length | Loss | Projector / bridge grad max |
| --- | --- | --- | --- | --- |
| doping (eval) | 2 / 28 | 78 | 0.552 | `2.5e-4` / `3.6e-3` |
| atomtxt (eval) | 3 / 4 | 71 | 0.0936 | `7.8e-6` / `6.3e-5` |
| polymorph (eval) | 24 / 24 | 92 | 0.604 | `2.6e-3` / `3.2e-3` |
| csp (train) | none / 8 | 73 | 0.00300 | none / `2.3e-5` |

These prompts are shorter than 128 tokens, so the context readout repeats its
first valid position as padding. This is a single-example connectivity check:
it does not validate training, generation, mixed precision or multiple devices.

### Batched Edit (resolved)

`--source` and `--cache` can be repeated (use `--cache none` for buckets
without inputs) to batch the first record of each source. An earlier run on
job `9234917` gave `grad is None` on the crystal projector for `batch_size > 1`
because `torch.nn.utils.rnn.pad_sequence` (`torch._C._nn.pad_sequence`)
dispatches to `torch::autograd::WarnNotImplemented` on Aurora XPU when IPEX is
imported. Replacing `pad_sequence` in `src/decoders/conditioning.py` with
`F.pad` + `torch.stack` fixed the issue.

On job `9246207`, the four-row mixed batch (`doping`, `csp`, `polymorph`,
`atomtxt`) passed end-to-end on XPU:
- Every row's batched readout matched its single-row positions (bf16 per-token
  relative error ≤ 7%, bounded at 0.1).
- `atoms_in=[2, 0, 24, 3]`, `atoms_out=[28, 8, 24, 4]`, `merged=[78, 73, 92, 71]`,
  `loss=0.504`, `projector_grad_max=9.7e-5`, `bridge_grad_max=6.76e-4`,
  `peak_mem_gb=4.81`.

The production `MatterGenBackend` + `CrystalDecoder` + ported
`src.connectors.alm_bridge.AtomsMapperProducerConsumer` (without `$ALM/src/alm`
on `PYTHONPATH`) also passed on job `9246207` (15.84M trainable bridge/adapter
params, 44.56M frozen CSP backbone params, `loss=0.161`, `proj_grad=2.24e-6`,
`base_emb_grad=0`, `new_emb_grad=2.25e-4`). Measured conditioning gradient
magnitudes at the checkpoint's `50/5` graph limits:
- Mode C `0.001` + zero bridge: step 0 `0`, step 1 `1.43e-13`.
- Mode C `0.1` + zero bridge: step 0 `0`, step 1 `5.22e-10`.
- Mode C `0.1` + `out_proj_init_std=0.02`: step 0 `3.97e-8`, step 1 `1.15e-7`.

Also validated on job `9246207`:
- **CSP generation on XPU:** `MatterGenBackend.generate(..., num_samples=2,
  atomic_numbers=[11, 11, 17, 17], diffusion_steps=10)` ran MatterGen's
  predictor-corrector loop on XPU and returned 2 valid CIF strings (`981` and
  `982` bytes).
- **2-rank XPU DDP (`xccl`):** two ranks switching across `text_lm` and
  `alm_edit` microbatches within the same gradient-accumulation step passed
  with zero reducer errors (`4.89 GB` peak per XPU) using
  `CCL_PROCESS_LAUNCHER=none CCL_ATL_TRANSPORT=ofi`.
- **Multi-route maximal-frozen gate:** one real OLMo-1B model ran `text_lm`,
  `scits_forecast`, `dream_expr`, and `alm_edit` sequentially on XPU with
  `base_vocab_unchanged=True`, `new_tokens_updated=True`, and `4.69 GB` peak.
