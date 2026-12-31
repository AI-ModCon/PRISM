import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import webdataset as wds
from applications.timeseries.eval_scits_numerical import (
    evaluate,
    score_cells,
    scoring_mask,
    summarize_cells,
    target_history_channels,
)


def test_imputation_scores_only_missing_input_with_valid_target():
    history = torch.tensor([[1., 1.], [0., 0.], [0., 0.], [4., 1.]])
    target = torch.tensor([1., 2., 3., 4.])
    valid = torch.tensor([True, True, False, True])
    metadata = {"task_type": "imputation", "history_value_channels": 1,
                "history_has_observation_mask": True}
    target, mask, _, _ = scoring_mask(target, valid, history, metadata)
    assert mask.flatten().tolist() == [False, True, False, False]
    with pytest.raises(ValueError, match="aligned"):
        scoring_mask(target[:3], valid[:3], history, metadata)


def test_cell_metrics_exclude_invalid_predictions_and_integrate_quantiles():
    target = torch.tensor([[2.], [4.]])
    predictions = torch.tensor([[[1., 2., 3.]], [[float("nan"), 4., 5.]]])
    cells = score_cells(target, torch.ones_like(target, dtype=torch.bool), predictions,
                        torch.tensor([[1.], [3.]]), (0.1, 0.5, 0.9))
    result = summarize_cells(cells, (0.1, 0.5, 0.9))
    assert result["eligible_cells"] == 2 and result["invalid_prediction_cells"] == 1
    assert result["mae"] == 0 and result["baseline_mae_all"] == 1
    assert result["pinball"]["0.1"] == pytest.approx(0.1)
    assert result["crps_flat_tail"] == pytest.approx(0.1)
    json.dumps(cells, allow_nan=False)


def test_forecast_subset_uses_source_target_channel_for_baseline(tmp_path):
    source = {
        "id": "stock", "input_ts": {"path": "stock.npy",
        "channel_detail": ["Open", "High", "Low", "Close", "Volume"]},
        "gt_result": {"channel_detail": ["Close"]},
    }
    (tmp_path / "source.jsonl").write_text(json.dumps(source) + "\n")
    metadata = {
        "id": "stock", "task_type": "forecasting", "history_value_channels": 5,
        "history_has_observation_mask": False, "source": str(tmp_path),
        "metadata_path": "source.jsonl", "source_path": "stock.npy", "original_index": 0,
        "gt_result": {"channel_detail": ["Close"]},
    }
    channels, source_path = target_history_channels(metadata, 1)
    assert channels == (3,)
    assert source_path == tmp_path / "source.jsonl"
    target, mask, history, observed = scoring_mask(
        torch.tensor([42.]), torch.tensor([True]),
        torch.tensor([[10., 11., 9., 12., 100.], [20., 21., 19., 22., 200.]]),
        metadata, channels,
    )
    assert history[observed].tolist() == [12., 22.]
    assert target[mask].tolist() == [42.]
    with pytest.raises(ValueError, match="Ambiguous or inconsistent"):
        target_history_channels({**metadata, "gt_result": {"channel_detail": ["Open"]}}, 1)
    with pytest.raises(ValueError, match="without a mapping"):
        scoring_mask(torch.tensor([42.]), torch.tensor([True]), torch.zeros(2, 5), metadata)


def test_joint_route_never_receives_targets_and_reports_both_tasks(tmp_path):
    class Tokenizer:
        pad_token_id = 0

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[7, 8]]))

    class Model:
        encoders = {"time_series": SimpleNamespace(tokens_per_instance=lambda: 3)}
        decoders = {"time_series": SimpleNamespace(horizon=3, num_vars=5, quantiles=(0.1, 0.5, 0.9))}

        def eval(self):
            return self

        def forward_outputs(self, batch, *, requested_outputs):
            assert requested_outputs == ["time_series"]
            assert "time_series_target" not in batch and "time_series_target_mask" not in batch
            assert "text_labels" not in batch
            return SimpleNamespace(predictions={"time_series": torch.tensor(
                [[[[1., 2., 3.]], [[1., 2., 3.]], [[1., 2., 3.]]]]
            )})

    def npy(value):
        out = io.BytesIO()
        np.save(out, np.asarray(value, dtype=np.float32), allow_pickle=False)
        return out.getvalue()

    shard = tmp_path / "val.tar"
    source = {"id": "stock", "input_ts": {"path": "stock.npy",
              "channel_detail": ["Open", "High", "Low", "Close", "Volume"]},
              "gt_result": {"channel_detail": ["Close"]}}
    (tmp_path / "source.jsonl").write_text(json.dumps(source) + "\n")
    with wds.TarWriter(str(shard), encoder=False) as writer:
        for task in ("forecasting", "imputation"):
            metadata = {"id": task, "task_id": "test", "task_type": task,
                        "history_value_channels": 1, "history_has_observation_mask": True}
            writer.write({"__key__": task, "meta.json": json.dumps(metadata).encode(),
                          "text": b"predict", "ts.npy": npy([[1, 1], [0, 0], [3, 1]]),
                          "gt_ts.npy": npy([1, 2, 3]), "gt_ts_mask.npy": npy([1, 1, 1])})
        metadata = {"id": "stock", "task_id": "stock", "task_type": "forecasting",
                    "history_value_channels": 5, "history_has_observation_mask": False,
                    "source": str(tmp_path), "metadata_path": "source.jsonl",
                    "source_path": "stock.npy", "original_index": 0,
                    "gt_result": {"channel_detail": ["Close"]}}
        writer.write({"__key__": "stock", "meta.json": json.dumps(metadata).encode(),
                      "text": b"predict", "ts.npy": npy([[10, 11, 9, 12, 100],
                                                           [20, 21, 19, 22, 200]]),
                      "gt_ts.npy": npy([1, 2, 3]), "gt_ts_mask.npy": npy([1, 1, 1])})
    config = SimpleNamespace(is_interleaved_qa=True, ts_projector="linear",
                             max_merged_seq_length=256,
                             modality_start_end_token_indices={"time_series": (500, 501)})
    result = evaluate(Model(), Tokenizer(), config, [shard], device="cpu")
    assert result["tasks"]["forecasting"]["metrics"]["eligible_cells"] == 6
    assert result["tasks"]["imputation"]["metrics"]["eligible_cells"] == 1
    assert result["tasks"]["imputation"]["metrics"]["mae"] == 0
    stock = next(record for record in result["records"] if record["id"] == "stock")
    assert stock["target_history_channels"] == (3,)
    assert stock["decoder_statistics_history_channels"] == (0,)
    assert all(cell["baseline"] == 22 for cell in stock["cells"])
    assert result["channel_mapping_sources"][0]["path"] == str(tmp_path / "source.jsonl")
