import io
import json
import tarfile

import numpy as np
import pytest
import webdataset as wds

from applications.timeseries.qualify_scits_numerical import qualify_dataset


def _npy(array):
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return buffer.getvalue()


def _source(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "input.csv").write_text("1\nX\n3\n")
    (raw / "target.csv").write_text("1\n2\n3\n")
    dataset = tmp_path / "numerical"
    manifest = {"train_samples": 1, "val_samples": 1}
    for split in ("shards", "val_shards"):
        directory = dataset / split
        directory.mkdir(parents=True)
        name = f"{split}.tar"
        metadata = {
            "source": str(raw), "source_path": "input.csv",
            "gt_ts": {"path": "target.csv"}, "task_type": "imputation",
        }
        with wds.TarWriter(str(directory / name), encoder=False) as writer:
            writer.write({
                "__key__": split,
                "meta.json": json.dumps(metadata).encode(),
                "text": b"question",
                "ts.npy": _npy(np.array([[1, 1], [2, 0], [3, 1]], dtype=np.float32)),
                "gt_ts.npy": _npy(np.array([1, 2, 3], dtype=np.float32)),
                "gt_ts_mask.npy": _npy(np.array([True, True, True])),
            })
        manifest[split] = [{"name": name, "samples": 1, "size_bytes": (directory / name).stat().st_size}]
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    return dataset, raw


def test_qualification_checks_sources_and_preserves_samples(tmp_path):
    dataset, _ = _source(tmp_path)
    output = tmp_path / "qualified"
    audit = qualify_dataset(dataset, output)
    assert audit["splits"]["shards"]["task_counts"] == {"imputation": 1}
    assert audit["splits"]["val_shards"]["missing_history_cells"] == {"imputation": 1}
    with tarfile.open(output / "shards" / "shards.tar") as archive:
        metadata = json.load(archive.extractfile("shards.meta.json"))
        assert metadata["history_value_channels"] == 1
        assert metadata["history_has_observation_mask"] is True
        assert archive.extractfile("shards.text").read() == b"question"
        np.testing.assert_array_equal(
            np.load(io.BytesIO(archive.extractfile("shards.ts.npy").read()), allow_pickle=False),
            [[1, 1], [2, 0], [3, 1]],
        )


@pytest.mark.parametrize(
    ("name", "contents", "message"),
    [("input.csv", "1\nX\n5\n", "history differs"),
     ("target.csv", "1\n2\n5\n", "target differs")],
)
def test_qualification_never_publishes_if_source_changed(tmp_path, name, contents, message):
    dataset, raw = _source(tmp_path)
    (raw / name).write_text(contents)
    output = tmp_path / "qualified"
    with pytest.raises(ValueError, match=message):
        qualify_dataset(dataset, output)
    assert not output.exists()
    assert output.with_name("qualified.incomplete").exists()
