#!/bin/bash
# =============================================================================
# Image extra: fast Mamba-2 kernels (mamba-ssm + causal-conv1d) for NemotronH /
# Mamba-2 backbones. Enable with PRISM_EXTRAS=mamba-kernels in
# build_prism_sif.slurm. It runs inside %post, with the image's python3.
#
# The prebuilt kernels-community builds on the Hugging Face Hub are installed
# as ordinary packages, NOT through the `kernels` package:
#   - With `kernels` installed, transformers resolves the kernel version on the
#     Hub at run time (get_kernel(..., version=1)). That needs network access,
#     which Kestrel compute nodes do not have.
#   - Without `kernels`, transformers imports local `mamba_ssm` /
#     `causal_conv1d` packages, gated by is_mamba_ssm_available() and
#     is_causal_conv1d_available(). Those check pip metadata, so a minimal
#     .dist-info is written next to each package.
#
# The Hub only has builds for released torch versions: torch 2.10/2.11 x
# cu126/128/130 at the time of writing. A torch 2.13 pre-release has none, so
# this extra is for the pytorch/2.11.0 module image. It fails the build rather
# than installing a mismatched binary.
# =============================================================================
set -euo pipefail

# transformers < 5.3 (the SciTS pin, 5.2.0) resolves Mamba kernels through
# `kernels` on the Hub at run time whenever that package is importable. That
# needs network, so it must be absent there. transformers >= 5.3 requires
# `kernels`, but uses Hub kernels only when loading with use_kernels=True.
# Otherwise it prefers the locally installed mamba_ssm / causal_conv1d
# packages (integrations/hub_kernels.py, use_kernel_func_from_hub_with_fallback).
if python3 -c 'import kernels' 2>/dev/null; then
    if python3 -c 'import transformers, sys; from packaging.version import Version as V; sys.exit(V(transformers.__version__) < V("5.3"))'; then
        echo ">>> 'kernels' installed (transformers >= 5.3 requires it); local packages still take precedence"
    else
        echo "FATAL: 'kernels' is installed with transformers < 5.3, which would fetch"
        echo "       kernels from the Hub at run time instead of using these."
        exit 1
    fi
fi

read -r TORCH_MM CUDA_MAJOR TORCH_RELEASE < <(python3 - <<'PY'
import torch
from packaging.version import Version
v = Version(torch.__version__)
print(f"{v.major}{v.minor}", torch.version.cuda.split(".")[0], f"{v.major}.{v.minor}.{v.micro}")
PY
)
# Hub builds exist per CUDA minor (cu126/cu128/cu130). The CUDA 13 runtime
# loads any cu13x build, so use cu130 for 13.x.
case "$CUDA_MAJOR" in
    13) CU=cu130 ;;
    12) CU=cu128 ;;
    *) echo "FATAL: no kernels-community mapping for CUDA $CUDA_MAJOR"; exit 1 ;;
esac
VARIANT="torch${TORCH_MM}-cxx11-${CU}-x86_64-linux"
echo ">>> mamba-kernels: torch $TORCH_RELEASE -> variant $VARIANT"

# Triton, pinned to what this torch release requires on PyPI (torch 2.11.0
# needs triton==3.6.0). mamba-ssm's SSD scan ops are Triton kernels.
TRITON_REQ=$(python3 - "$TORCH_RELEASE" <<'PY'
import json, sys, urllib.request
d = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/torch/{sys.argv[1]}/json"))
reqs = [r.split(";")[0].strip() for r in d["info"]["requires_dist"] or [] if r.startswith("triton")]
print(reqs[0] if reqs else "")
PY
)
[ -n "$TRITON_REQ" ] || { echo "FATAL: torch $TORCH_RELEASE on PyPI names no triton pin"; exit 1; }
python3 -m pip install --no-deps "$TRITON_REQ"

SITE=$(python3 -c 'import site; print(site.getsitepackages()[0])')
python3 - "$VARIANT" "$SITE" <<'PY'
import json, shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download

variant, site = sys.argv[1], Path(sys.argv[2])
# (Hub repo, import name, dist version). The version must be >= 2.0.4 for
# transformers' is_mamba_2_ssm_available(). The local tag records the source.
specs = [
    ("kernels-community/mamba-ssm", "mamba_ssm", "2.2.6+kernels.v1"),
    ("kernels-community/causal-conv1d", "causal_conv1d", "1.5.0+kernels.v1"),
]
for repo, pkg, version in specs:
    snap = Path(snapshot_download(repo, revision="v1", allow_patterns=[f"build/{variant}/*"]))
    src = snap / "build" / variant
    if not (src / "__init__.py").exists():
        raise SystemExit(f"FATAL: {repo} has no build for {variant}")
    meta = json.loads((src / "metadata.json").read_text())
    dst = site / pkg
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    dist = site / f"{pkg}-{version}.dist-info"
    dist.mkdir(exist_ok=True)
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {pkg}\nVersion: {version}\n"
                                   f"Summary: {repo}@v1 build {variant} ({meta.get('id')})\n")
    (dist / "INSTALLER").write_text("prism-kestrel-extras\n")
    (dist / "RECORD").write_text("")
    print(f">>> installed {repo}@v1 ({meta.get('id')}) as {dst}")
PY

# Compatibility for mamba-ssm's fused training path
# (mamba_split_conv1d_scan_combined, used whenever a NemotronH/Mamba-2 mixer
# trains). It imports `causal_conv1d.causal_conv1d_interface.causal_conv1d_cuda`,
# the compiled extension of the original causal-conv1d package, and calls its
# causal_conv1d_fwd/bwd positionally. The kernels-community build has no such
# module, so the import fails and the fused path asserts "causal_conv1d_cuda is
# not available". The build's cpp_functions take exactly the extension's
# positional arguments and return the same tuple, so expose them under that
# name. %test checks the fused path against mamba-ssm's unfused reference on
# a GPU, forward and gradients.
CC1D_IFACE="$SITE/causal_conv1d/causal_conv1d_interface.py"
grep -q 'causal_conv1d_cuda = ' "$CC1D_IFACE" || cat >> "$CC1D_IFACE" <<'PY'


# --- PRISM: original-extension compatibility (containers/kestrel/extras/mamba-kernels.sh) ---
import types as _types

from .cpp_functions import (
    causal_conv1d_bwd_function as _bwd,
    causal_conv1d_fwd_function as _fwd,
    causal_conv1d_update_function as _update,
)

causal_conv1d_cuda = _types.SimpleNamespace(
    causal_conv1d_fwd=_fwd, causal_conv1d_bwd=_bwd, causal_conv1d_update=_update
)
PY

# Import check without a GPU. Loading the .so links against torch, so this
# catches a torch ABI mismatch at build time.
python3 - <<'PY'
import importlib.metadata as md
import causal_conv1d, mamba_ssm
from transformers.utils.import_utils import _is_package_available

# The lookup the NemotronH remote code does (transformers >= 5.3
# resolve_internal_import): the last name at the top level first, then the
# full path. A plain dotted walk fails because mamba_ssm re-exports
# selective_state_update as a function over the submodule name.
def resolve(mod, path):
    return getattr(mod, path.split(".")[-1], None) or None

for path in ("ops.triton.selective_state_update.selective_state_update",
             "ops.triton.ssd_combined.mamba_chunk_scan_combined",
             "ops.triton.ssd_combined.mamba_split_conv1d_scan_combined"):
    assert callable(resolve(mamba_ssm, path)), f"mamba_ssm does not export {path}"
assert callable(causal_conv1d.causal_conv1d_fn) and callable(causal_conv1d.causal_conv1d_update)
assert _is_package_available("mamba_ssm") and _is_package_available("causal_conv1d")
import mamba_ssm.ops.triton.ssd_combined as _ssd
assert _ssd.causal_conv1d_cuda is not None, "fused path still lacks causal_conv1d_cuda"
print(">>> mamba-kernels importable:", md.version("mamba_ssm"), md.version("causal_conv1d"))
PY
