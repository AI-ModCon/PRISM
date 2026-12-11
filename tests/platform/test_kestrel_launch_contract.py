import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.launcher, pytest.mark.kestrel]


@pytest.mark.parametrize(
    ("nodes", "gpus", "world_size"),
    [(1, 4, 4), (2, 4, 8)],
)
def test_kestrel_launcher_topology_contract(
    tmp_path: Path,
    nodes: int,
    gpus: int,
    world_size: int,
):
    pytest.importorskip("yaml")

    design = tmp_path / "design.yaml"
    design.write_text(
        "\n".join(
            [
                "experiments:",
                "  - id: TEST-KESTREL",
                "    name: kestrel test",
                "    resources:",
                "      ngpus: 4",
                "    common_overrides:",
                "      training.max_steps: 2",
            ]
        )
    )

    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools" / "launch_kestrel.py"),
            "--file",
            str(design),
            "--id",
            "TEST_KESTREL",
            "--design",
            "TEST-KESTREL",
            "--nodes",
            str(nodes),
            "--gpus-per-node",
            str(gpus),
            "--dry-run",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
    assert f"{nodes} node(s) x {gpus} GPU(s) = {world_size} total ranks" in result.stdout

    script_line = next(
        line for line in result.stdout.splitlines() if line.startswith("Generated Run Script: ")
    )
    generated = script_line.split(": ", 1)[1].strip()
    script_text = (tmp_path / generated).read_text()

    assert f"#SBATCH --nodes={nodes}" in script_text
    assert f"#SBATCH --gres=gpu:h100:{gpus}" in script_text
    assert "#SBATCH --partition=gpu-h100" in script_text
    assert "#SBATCH --exclusive" in script_text
    assert f"--nnodes={nodes}" in script_text
    assert f"--nproc-per-node={gpus}" in script_text
    assert "--rdzv-backend=c10d" in script_text
    assert "bash -lc" not in script_text
    assert '"$PRISM_DIR/.venv/bin/python" -m torch.distributed.run' in script_text
    assert "USE_NATIVE_DDP=1" in script_text
