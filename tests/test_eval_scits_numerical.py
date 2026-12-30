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


def test_joint_route_never_receives_targets_and_reports_both_tasks(tmp_path):
    class Tokenizer:
        pad_token_id = 0

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[7, 8]]))

    class Model:
        encoders = {"time_series": SimpleNamespace(tokens_per_instance=lambda: 3)}
        decoders = {"time_series": SimpleNamespace(horizon=3, num_vars=1, quantiles=(0.1, 0.5, 0.9))}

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
    with wds.TarWriter(str(shard), encoder=False) as writer:
        for task in ("forecasting", "imputation"):
            metadata = {"id": task, "task_id": "test", "task_type": task,
                        "history_value_channels": 1, "history_has_observation_mask": True}
            writer.write({"__key__": task, "meta.json": json.dumps(metadata).encode(),
                          "text": b"predict", "ts.npy": npy([[1, 1], [0, 0], [3, 1]]),
                          "gt_ts.npy": npy([1, 2, 3]), "gt_ts_mask.npy": npy([1, 1, 1])})
    config = SimpleNamespace(is_interleaved_qa=True, ts_projector="linear",
                             max_merged_seq_length=256,
                             modality_start_end_token_indices={"time_series": (500, 501)})
    result = evaluate(Model(), Tokenizer(), config, [shard], device="cpu")
    assert result["tasks"]["forecasting"]["metrics"]["eligible_cells"] == 3
    assert result["tasks"]["imputation"]["metrics"]["eligible_cells"] == 1
    assert result["tasks"]["imputation"]["metrics"]["mae"] == 0
