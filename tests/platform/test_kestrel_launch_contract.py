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


@pytest.mark.parametrize("nodes", [1, 2])
def test_kestrel_launcher_apptainer_image(tmp_path: Path, nodes: int):
    pytest.importorskip("yaml")
    design = tmp_path / "design.yaml"
    design.write_text(
        "\n".join(
            [
                "experiments:",
                "  - id: TEST-KESTREL-SIF",
                "    name: kestrel apptainer test",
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
            "TEST_SIF",
            "--design",
            "TEST-KESTREL-SIF",
            "--nodes",
            str(nodes),
            "--dataset-config",
            "/shared/scits.yaml",
            "--stage-dataset-groups-local",
            "--sif",
            "/scratch/images/prism.sif",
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

    # The image replaces the module + venv everywhere, including staging.
    assert "export PRISM_SIF=/scratch/images/prism.sif" in script_text
    assert 'source "$PRISM_DIR/containers/kestrel/prism_apptainer.sh"' in script_text
    assert "module -q load pytorch" not in script_text
    assert ".venv" not in script_text
    assert script_text.count('apptainer exec "$PRISM_SIF" python3') == 2
    # Host Python/library variables must not leak into the container.
    assert "env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV -u LD_LIBRARY_PATH" in script_text
    # c10d rendezvous must use the head hostname: an hsn0 IP never matches the
    # local hostname, so no agent would host the store.
    assert 'MASTER_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)' in script_text
    assert "prism_node_ip" not in script_text
    # Only single-node steps need an explicit VNI request.
    assert ("--network=single_node_vni" in script_text) == (nodes == 1)
    assert "bash -lc" not in script_text


def test_kestrel_launcher_variant_inherits_dataset_groups(tmp_path: Path):
    """A variant must keep its parent experiment's default_dataset_groups."""
    pytest.importorskip("yaml")
    design = tmp_path / "design.yaml"
    design.write_text(
        "\n".join(
            [
                "experiments:",
                "  - id: TEST-PARENT",
                "    name: parent",
                "    default_dataset_groups: scits",
                "    common_overrides:",
                "      training.max_steps: 2",
                "    variants:",
                "      - id: TEST-PARENT-SMOKE",
                "        name: smoke variant",
                "        overrides:",
                "          training.max_steps: 1",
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
            "TEST_VARIANT",
            "--design",
            "TEST-PARENT-SMOKE",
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
    assert "export USE_MULTI_DATASET=1" in script_text
    assert "export DATASET_GROUPS=scits" in script_text
    assert "training.max_steps=1" in script_text


@pytest.mark.parametrize(("extra", "expected"), [([], "192G"), (["--mem", "320G"], "320G")])
def test_kestrel_launcher_mem(tmp_path: Path, extra: list[str], expected: str):
    pytest.importorskip("yaml")
    design = tmp_path / "design.yaml"
    design.write_text("experiments:\n  - id: TEST-MEM\n    name: mem\n")
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, str(repo_root / "tools" / "launch_kestrel.py"), "--file", str(design),
         "--id", "TEST_MEM", "--design", "TEST-MEM", "--dry-run", *extra],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    generated = next(
        line.split(": ", 1)[1].strip()
        for line in result.stdout.splitlines()
        if line.startswith("Generated Run Script: ")
    )
    assert f"#SBATCH --mem={expected}" in (tmp_path / generated).read_text()


def test_kestrel_launcher_prefetch(tmp_path: Path):
    """--prefetch warms each node's page cache before training, paths quoted safely."""
    pytest.importorskip("yaml")
    design = tmp_path / "design.yaml"
    design.write_text("experiments:\n  - id: TEST-PF\n    name: prefetch\n")
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, str(repo_root / "tools" / "launch_kestrel.py"), "--file", str(design),
         "--id", "TEST_PF", "--design", "TEST-PF", "--nodes", "2", "--dry-run",
         "--prefetch", "/scratch/models/with space", "--prefetch", "/scratch/other"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    generated = next(
        line.split(": ", 1)[1].strip()
        for line in result.stdout.splitlines()
        if line.startswith("Generated Run Script: ")
    )
    text = (tmp_path / generated).read_text()
    assert 'find "/scratch/models/with space" "/scratch/other" -type f' in text
    assert text.index("prefetched into page cache") < text.index("-m torch.distributed.run")
    assert "--ntasks=2 --ntasks-per-node=1" in text
