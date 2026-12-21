import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.launcher, pytest.mark.kestrel]


def test_kestrel_variant_inherits_parent_metadata(tmp_path: Path):
    pytest.importorskip("yaml")
    design = tmp_path / "design.yaml"
    design.write_text(
        "\n".join(
            [
                "experiments:",
                "  - id: TEST-KESTREL-PARENT",
                "    default_dataset_groups: scits",
                "    resources:",
                "      ngpus: 4",
                "      walltime: '02:00:00'",
                "    common_overrides:",
                "      training.batch_size: 8",
                "    variants:",
                "      - id: TEST-KESTREL-VARIANT",
                "        overrides:",
                "          training.max_steps: 20",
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
            "TEST_KESTREL_VARIANT",
            "--design",
            "TEST-KESTREL-VARIANT",
            "--nodes",
            "1",
            "--gpus-per-node",
            "4",
            "--stage-dataset-groups-local",
            "--dry-run",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
    script_text = _generated_script(tmp_path, result.stdout)
    assert "#SBATCH --time=02:00:00" in script_text
    assert "training.batch_size=8" in script_text
    assert "training.max_steps=20" in script_text
    assert "export DATASET_GROUPS=scits" in script_text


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
    assert "export USE_MULTI_DATASET=0" in script_text
    assert "scripts/stage_shards.py" in script_text
    assert 'export WEBDATASET_LOCAL_PATH="$LOCAL_SHARDS_DIR"' in script_text
    assert "export WEBDATASET_LOCAL_MODALITY=time_series" in script_text
    assert 'export LOCAL_SHARDS_DIR=/tmp/local_wds/"webdataset-$SLURM_JOB_ID"' in script_text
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
    # The rm -rf in group staging must only ever hit a job-specific directory.
    assert 'export LOCAL_SHARDS_DIR="${TMPDIR:-/tmp}/webdataset-$SLURM_JOB_ID"' in script_text
    assert "bash -lc" not in script_text


def _run_launcher(tmp_path: Path, design_yaml: str, *args: str, env=None):
    pytest.importorskip("yaml")
    design = tmp_path / "design.yaml"
    design.write_text(design_yaml)
    repo_root = Path(__file__).resolve().parents[2]
    return subprocess.run(
        [sys.executable, str(repo_root / "tools" / "launch_kestrel.py"), "--file", str(design), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def _generated_script(tmp_path: Path, stdout: str) -> str:
    generated = next(
        line.split(": ", 1)[1].strip()
        for line in stdout.splitlines()
        if line.startswith("Generated Run Script: ")
    )
    return (tmp_path / generated).read_text()


@pytest.mark.parametrize(
    ("group", "config_source"),
    [
        ("pixmo", "default"),
        ("pixmo", "environment"),
        ("pixmo", "explicit"),
        ("scits", "default"),
    ],
)
def test_kestrel_group_staging_config_precedence(
    tmp_path: Path, group: str, config_source: str
):
    repo_dir = tmp_path / "prism"
    fallback = (
        repo_dir / "_local" / "scits-health.yaml"
        if group == "scits"
        else repo_dir / "src" / "conf" / "data" / "daos_datasets.yaml"
    )
    fallback.parent.mkdir(parents=True)
    fallback.touch()
    inherited = tmp_path / "inherited.yaml"
    inherited.touch()
    explicit = tmp_path / "explicit config.yaml"
    explicit.touch()
    args = [
        "--id", "T", "--design", "TEST-KESTREL-TIME",
        "--dataset-groups", group, "--stage-dataset-groups-local", "--dry-run",
    ]
    env = os.environ.copy()
    env.pop("DATASET_CONFIG", None)
    if config_source in {"environment", "explicit"}:
        env["DATASET_CONFIG"] = str(inherited)
    if config_source == "explicit":
        args.extend(["--dataset-config", str(explicit)])

    result = _run_launcher(tmp_path, _WALLTIME_DESIGN, *args, env=env)
    assert result.returncode == 0, result.stderr
    script = _generated_script(tmp_path, result.stdout)
    config_lines = [
        line for line in script.splitlines()
        if line.startswith("export DATASET_CONFIG=") or line.startswith('if [ ! -r "$DATASET_CONFIG" ]')
    ]
    env["PRISM_DIR"] = str(repo_dir)
    result = subprocess.run(
        ["bash", "-eu", "-c", "\n".join(config_lines) + '\nprintf "%s\\n" "$DATASET_CONFIG"'],
        env=env, capture_output=True, text=True, check=False,
    )
    expected = {"default": fallback, "environment": inherited, "explicit": explicit}[config_source]
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected)


@pytest.mark.parametrize("config_source", ["explicit", "default", "scits"])
def test_kestrel_group_config_failure_reports_path(tmp_path: Path, config_source: str):
    repo_dir = tmp_path / "prism"
    if config_source == "explicit":
        missing = tmp_path / "missing config.yaml"
    elif config_source == "scits":
        missing = repo_dir / "_local" / "scits-health.yaml"
    else:
        missing = repo_dir / "src" / "conf" / "data" / "daos_datasets.yaml"
    group = "scits" if config_source == "scits" else "pixmo"
    args = [
        "--id", "T", "--design", "TEST-KESTREL-TIME",
        "--dataset-groups", group, "--stage-dataset-groups-local", "--dry-run",
    ]
    if config_source == "explicit":
        args.extend(["--dataset-config", str(missing)])
    env = os.environ.copy()
    env.pop("DATASET_CONFIG", None)
    env["PRISM_DIR"] = str(repo_dir)
    result = _run_launcher(
        tmp_path, _WALLTIME_DESIGN, *args, env=env,
    )
    assert result.returncode == 0, result.stderr
    script = _generated_script(tmp_path, result.stdout)
    config_lines = [
        line for line in script.splitlines()
        if line.startswith("export DATASET_CONFIG=") or line.startswith('if [ ! -r "$DATASET_CONFIG" ]')
    ]
    result = subprocess.run(
        ["bash", "-eu", "-c", "\n".join(config_lines)],
        env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert str(missing) in result.stderr


_WALLTIME_DESIGN = "\n".join(
    [
        "experiments:",
        "  - id: TEST-KESTREL-TIME",
        "    name: kestrel time test",
        "    resources:",
        '      walltime: "04:00:00"',
        "    common_overrides:",
        "      training.max_steps: 2",
    ]
)


def _env_without_account():
    import os

    env = dict(os.environ)
    env.pop("SLURM_ACCOUNT", None)
    return env


def test_kestrel_launcher_explicit_time_beats_design_walltime(tmp_path: Path):
    result = _run_launcher(
        tmp_path, _WALLTIME_DESIGN, "--id", "T", "--design", "TEST-KESTREL-TIME",
        "--time", "01:00:00", "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    assert "#SBATCH --time=01:00:00" in _generated_script(tmp_path, result.stdout)


def test_kestrel_launcher_uses_design_walltime_by_default(tmp_path: Path):
    result = _run_launcher(
        tmp_path, _WALLTIME_DESIGN, "--id", "T", "--design", "TEST-KESTREL-TIME", "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    assert "#SBATCH --time=04:00:00" in _generated_script(tmp_path, result.stdout)


def test_kestrel_launcher_has_no_default_account(tmp_path: Path):
    result = _run_launcher(
        tmp_path, _WALLTIME_DESIGN, "--id", "T", "--design", "TEST-KESTREL-TIME", "--dry-run",
        env=_env_without_account(),
    )
    assert result.returncode == 0, result.stderr
    assert "--account" not in _generated_script(tmp_path, result.stdout)


def test_kestrel_launcher_writes_account_into_script(tmp_path: Path):
    result = _run_launcher(
        tmp_path, _WALLTIME_DESIGN, "--id", "T", "--design", "TEST-KESTREL-TIME",
        "--account", "myalloc", "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    assert "#SBATCH --account=myalloc" in _generated_script(tmp_path, result.stdout)


def test_kestrel_launcher_submit_requires_account(tmp_path: Path):
    result = _run_launcher(
        tmp_path, _WALLTIME_DESIGN, "--id", "T", "--design", "TEST-KESTREL-TIME", "--submit",
        env=_env_without_account(),
    )
    assert result.returncode != 0
    assert "--account" in result.stderr


def test_kestrel_launcher_rejects_unknown_flags(tmp_path: Path):
    result = _run_launcher(
        tmp_path, _WALLTIME_DESIGN, "--id", "T", "--design", "TEST-KESTREL-TIME",
        "--num-nodes", "2", "--dry-run",
    )
    assert result.returncode != 0
    assert "--num-nodes" in result.stderr


def test_kestrel_launcher_single_gpu_is_not_exclusive(tmp_path: Path):
    result = _run_launcher(
        tmp_path, _WALLTIME_DESIGN, "--id", "T", "--design", "TEST-KESTREL-TIME",
        "--gpus-per-node", "1", "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    script_text = _generated_script(tmp_path, result.stdout)
    assert "#SBATCH --exclusive" not in script_text
    assert "#SBATCH --gres=gpu:h100:1" in script_text
    assert "#SBATCH --cpus-per-task=16" in script_text
    assert "#SBATCH --mem=48G" in script_text


def test_kestrel_launcher_honours_submit_time_hf_home(tmp_path: Path):
    result = _run_launcher(
        tmp_path, _WALLTIME_DESIGN, "--id", "T", "--design", "TEST-KESTREL-TIME", "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    script_text = _generated_script(tmp_path, result.stdout)
    assert 'export HF_HOME="${HF_HOME:-$PRISM_DIR/_local/huggingface}"' in script_text
    assert 'export HF_HUB_CACHE="$HF_HOME/hub"' in script_text
