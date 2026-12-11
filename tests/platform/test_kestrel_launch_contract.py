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


def test_kestrel_launcher_stages_single_webdataset(tmp_path: Path):
    pytest.importorskip("yaml")
    design = tmp_path / "design.yaml"
    design.write_text(
        "\n".join(
            [
                "experiments:",
                "  - id: TEST-KESTREL-WDS",
                "    name: kestrel wds staging test",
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
            "TEST_WDS",
            "--design",
            "TEST-KESTREL-WDS",
            "--nodes",
            "2",
            "--gpus-per-node",
            "4",
            "--webdataset-dir",
            "/shared/wds/scits",
            "--webdataset-modality",
            "time_series",
            "--local-shards-dir",
            "/tmp/local_wds",
            "--dry-run",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
    generated = next(
        line.split(": ", 1)[1].strip()
        for line in result.stdout.splitlines()
        if line.startswith("Generated Run Script: ")
    )
    script_text = (tmp_path / generated).read_text()
    assert "scripts/stage_shards.py" in script_text
    assert 'export WEBDATASET_LOCAL_PATH="$LOCAL_SHARDS_DIR"' in script_text
    assert "export WEBDATASET_LOCAL_MODALITY=time_series" in script_text
    assert "export LOCAL_SHARDS_DIR=/tmp/local_wds" in script_text
    assert "bash -lc" not in script_text


def test_kestrel_launcher_stages_dataset_groups_local(tmp_path: Path):
    pytest.importorskip("yaml")
    design = tmp_path / "design.yaml"
    design.write_text(
        "\n".join(
            [
                "experiments:",
                "  - id: TEST-KESTREL-GROUPS",
                "    name: kestrel group staging test",
                "    default_dataset_groups: scits",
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
            "TEST_GROUPS",
            "--design",
            "TEST-KESTREL-GROUPS",
            "--nodes",
            "2",
            "--gpus-per-node",
            "4",
            "--dataset-root",
            "/shared/data",
            "--dataset-config",
            "/shared/scits.yaml",
            "--stage-dataset-groups-local",
            "--stage-shards-per-dataset-per-node",
            "4",
            "--dry-run",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
    generated = next(
        line.split(": ", 1)[1].strip()
        for line in result.stdout.splitlines()
        if line.startswith("Generated Run Script: ")
    )
    script_text = (tmp_path / generated).read_text()
    assert "scripts/stage_dataset_groups.py" in script_text
    assert "export DATASET_SOURCE_ROOT=/shared/data" in script_text
    assert 'export DATASET_ROOT="$LOCAL_SHARDS_DIR"' in script_text
    assert "export WEBDATASET_PARTITION_BY=local" in script_text
    assert "--max-shards-per-dataset-per-node 4" in script_text
    assert "bash -lc" not in script_text
