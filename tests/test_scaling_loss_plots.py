import json

import pytest

from applications.timeseries import scaling_loss_plots as plots

pytestmark = pytest.mark.unit


def test_best_checkpoint_uses_global_minimum():
    assert plots.best_checkpoint([
        (500, 3.0), (1000, 4.0), (1500, 5.0), (2000, 6.0),
        (2500, 1.0), (3000, 10.0),
    ]) == 2500


def test_best_checkpoint_ties_choose_earliest():
    assert plots.best_checkpoint([(1500, 1.0), (500, 1.0), (1000, 2.0)]) == 500


def test_best_checkpoint_requires_finite_loss():
    assert plots.best_checkpoint([(500, float("nan")), (1000, 2.0),
                                  (1500, float("inf"))]) == 1000
    with pytest.raises(ValueError, match="No finite"):
        plots.best_checkpoint([])
    with pytest.raises(ValueError, match="No finite"):
        plots.best_checkpoint([(500, float("nan"))])


@pytest.mark.parametrize("spec", ["", "3-1", "0,0", "0-2,2", "0,,1", "gpu"])
def test_invalid_gpu_specifications_fail(spec):
    with pytest.raises(ValueError):
        plots.parse_gpus(spec)


def test_valid_gpu_specification():
    assert plots.parse_gpus("0-2,4") == ["0", "1", "2", "4"]


@pytest.mark.parametrize("tasks", [
    {},
    {"scits_text": {"loss": 0.1}, "scits_numerical": {"loss": None}},
    {"scits_text": {"loss": 0.1}, "scits_numerical": {"loss": float("nan")}},
    {"scits_text": {"loss": 0.1, "nonfinite_batches": 1},
     "scits_numerical": {"loss": 0.2}},
])
def test_collect_rejects_incomplete_or_nonfinite_results(tmp_path, tasks):
    (tmp_path / plots.RESULT_NAME).write_text(json.dumps({"tasks": tasks}))
    with pytest.raises(ValueError, match="missing loss|nonfinite"):
        plots.collect([{"checkpoint": str(tmp_path)}])


def test_selection_uses_latest_eval_only_at_saved_steps(tmp_path):
    args = plots.parse_args(["select", "--outputs", str(tmp_path / "outputs"),
                             "--out-dir", str(tmp_path / "results")])
    root = (args.outputs / f"PRISM-OLMO-1B-SCITS-TASK-MIXTURE-BACKBONE-TEXT0-s0-{args.sweep_id}"
            / "2026-10-14" / "21-10-59" / "checkpoints")
    root.mkdir(parents=True)
    for step in (500, 1000, 1500):
        (root / f"step_{step}").mkdir()
    records = [
        {"event": "eval", "loss_source": "held_out_validation", "step": step, "loss": loss}
        for step, loss in [(500, 3.0), (750, 0.01), (1000, 1.0),
                           (1500, 4.0), (1000, 2.0)]
    ]
    records.append({"event": "eval", "loss_source": "held_out_validation_task",
                    "step": 1500, "loss": 0.001})
    (root / "perf.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    selection = plots.select(args)
    assert len(selection) == 1
    assert selection[0]["step"] == 1000
    assert selection[0]["combined_val_loss"] == 2.0
    assert selection[0]["selection_method"] == plots.SELECTION_METHOD
    assert plots.load_selection(args) == selection
    path = args.out_dir / f"{args.sweep_id}_early_stop_selection.json"
    path.write_text(json.dumps({"patience": 3, "runs": []}))
    assert plots.load_selection(args) == selection


def test_plot_units_mixture_legend_and_unjittered_detail():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        {"model": model, "method": "BACKBONE", "text_rate": rate,
         "numerical_loss": 0.25 + rate / 1000, "text_loss": 0.08 + rate / 10000,
         "step": 1000}
        for model in plots.MODEL_STYLE
        for rate in plots.RATE_MARKERS
    ]
    fig, (overview, detail) = plt.subplots(2, 1)
    try:
        plots._draw(overview, rows, "BACKBONE", True)
        plots._draw(detail, rows, "BACKBONE", False, mixed_only=True)
        plots._figure_legends(fig)
        assert overview.get_xscale() == "log"
        assert detail.get_xscale() == detail.get_yscale() == "linear"
        assert "dimensionless" in detail.get_xlabel()
        assert "nats/token" in detail.get_ylabel()
        assert len(overview.collections) == 10
        mixed_rows = [r for r in rows if r["text_rate"] in (25, 50, 75)]
        assert len(detail.collections) == len(detail.texts) == 6
        for point, row in zip(detail.collections, mixed_rows):
            assert tuple(point.get_offsets()[0]) == (row["numerical_loss"], row["text_loss"])
        for model in plots.MODEL_STYLE:
            labels = [t for t in detail.texts
                      if t.get_color() == plots.MODEL_STYLE[model]["color"]]
            assert len({t.get_position() for t in labels}) == 3
        assert len(fig.legends) == 2
        assert [t.get_text() for t in fig.legends[1].get_texts()] == [
            f"{rate}% text / {100 - rate}% numerical" for rate in plots.RATE_MARKERS
        ]
        fig.canvas.draw()
    finally:
        plt.close(fig)
