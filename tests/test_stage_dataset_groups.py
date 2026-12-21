import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.data.multi_webdataset import MultiWebDataset, get_datasets_for_groups


@pytest.mark.parametrize(
    ("nodes", "cap", "staged_per_node", "used_per_node"),
    [(1, 0, 100, 50), (2, 0, 50, 25), (1, 4, 4, 2)],
)
def test_staged_dataset_proportion_applied_once(
    tmp_path: Path, nodes: int, cap: int, staged_per_node: int, used_per_node: int
):
    source = tmp_path / "source" / "dataset"
    shards = source / "shards"
    shards.mkdir(parents=True)
    shard_names = [f"shard-{index:06d}.tar" for index in range(100)]
    for name in shard_names:
        (shards / name).touch()
    (source / "manifest.json").write_text(
        json.dumps({"num_train_shards": 100, "shards": [{"name": name} for name in shard_names]})
    )
    config = {
        "groups": {"group": {"datasets": {"dataset": {"path": "dataset"}}}},
        "presets": {"subset": {"groups": ["group"], "proportion_overrides": {"dataset": 0.5}}},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    stage_script = Path(__file__).resolve().parents[1] / "scripts" / "stage_dataset_groups.py"
    ds_info = get_datasets_for_groups(config, "subset")[0]
    all_staged = set()
    for node in range(nodes):
        destination = tmp_path / f"node-{node}"
        subprocess.run(
            [
                sys.executable, str(stage_script),
                "--config", str(config_path),
                "--groups", "subset",
                "--dataset-root", str(source.parent),
                "--local-dir", str(destination),
                "--node-rank", str(node),
                "--num-nodes", str(nodes),
                "--max-shards-per-dataset-per-node", str(cap),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        manifest = json.loads((destination / "dataset" / "manifest.json").read_text())
        node_shards = {shard["name"] for shard in manifest["shards"]}
        assert len(node_shards) == staged_per_node
        assert not all_staged.intersection(node_shards)
        all_staged.update(node_shards)

        dataset = MultiWebDataset.__new__(MultiWebDataset)
        dataset.daos_mount = str(destination)
        assert len(dataset._get_shards_for_dataset(ds_info)) == used_per_node
