import json

import pytest
import webdataset as wds
from applications.timeseries.reformat_scits_mcq import _samples, reformat


def test_reformat_preserves_samples_and_non_mcq_payloads(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    records = [
        {
            "__key__": "mcq",
            "text": b"Question: Which?\nAnswer: Option B is correct.",
            "meta.json": json.dumps({"task_id": "MEU04", "task_type": "mcq",
                                     "gt_result": {"answer": "B"}}).encode(),
            "ts.npy": b"series",
        },
        {
            "__key__": "classification",
            "text": b"Question: Which?\nAnswer: normal",
            "meta.json": json.dumps({"task_id": "ASU03", "task_type": "classification"}).encode(),
            "ts.npy": b"other series",
        },
    ]
    manifest = {}
    for split in ("shards", "val_shards"):
        (source / split).mkdir(parents=True)
        path = source / split / "test.tar"
        with wds.TarWriter(str(path), encoder=False) as writer:
            for record in records:
                writer.write(record)
        manifest[split] = [{"name": path.name, "samples": len(records), "size_bytes": path.stat().st_size}]
    (source / "manifest.json").write_text(json.dumps(manifest))
    result = reformat(source, output)
    assert result["mcq_reformat"]["samples_by_split"] == {"shards": 1, "val_shards": 1}
    assert "followed by a period" in result["mcq_instruction"]
    out = list(_samples(output / "shards" / "test.tar"))
    assert out[0]["text"].endswith(b"\nAnswer: B. Option B is correct.")
    assert out[0]["meta.json"] == records[0]["meta.json"]
    assert out[0]["ts.npy"] == records[0]["ts.npy"]
    assert out[1]["text"] == records[1]["text"]
    with pytest.raises(FileExistsError):
        reformat(source, output)
