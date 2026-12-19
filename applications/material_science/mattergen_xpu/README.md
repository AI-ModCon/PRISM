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
were missing. The config still uses the smoke's 12-neighbor and 3-cell-image
limits instead of the checkpoint's 50 and 5.

On one staged eight-atom CSP example, float32 CPU and XPU loss differed by
approximately `3.1e-6`, and the maximum conditioning gradients were both
approximately `1.37e-5`, with the nonzero smoke bridge and IPA mode C at 0.1.
The CPU layer-norm autograd warning still occurred. With a zero producer
projection and IPA mode C at 0.001, the initial conditioning gradient was zero,
and its maximum after one update was approximately `8.34e-12`. These are
single-example connectivity checks, not a training initialization decision.

To repeat with the released config and checkpoint in their original directory
layout:

```bash
"$PYTHON" "$PRISM/applications/material_science/mattergen_xpu/csp_smoke.py" \
  --full-size --compare-cpu --checkpoint-dir "$CSP_DIR" \
  --checkpoint-sha256 cfd81a894a7c0158bfe214d0edc0c82258be70c2642b587920ac525b77d89fe8 \
  /flare/ModCon/pemami/data/webdataset/alm-complete/generation/csp/train/shard-000000.tar
```

The trained ALM bridge, OLMo-to-MatterGen path, generation, mixed precision,
and distributed training remain unvalidated.
