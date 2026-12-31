import io
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from applications.omnimodal.alm_bench_protocol import (
    conditioned_numbers,
    select_rows,
    task_metadata,
)
from applications.omnimodal.generate_alm_bench import generate
from applications.omnimodal.score_alm_bench import load_generations, score, score_row
from ase import Atoms
from ase.io import write


def _struct():
    return {
        "elements": ["Si", "O"], "lattice_mat": (np.eye(3) * 5).tolist(),
        "coords": [[0, 0, 0], [.5, .5, .5]], "cartesian": False,
    }


def _cif(*, symbols=("Si", "O"), scale=6, position=.22, distorted=True):
    buffer = io.BytesIO()
    atoms = Atoms(symbols=symbols, scaled_positions=[[0, 0, 0], [position] * 3],
                  cell=np.diag([scale, scale * (2 if distorted else 1), scale * (3 if distorted else 1)]),
                  pbc=True)
    write(buffer, atoms, format="cif")
    return buffer.getvalue().decode()


def _row(task, row_id, prompt, candidates, status="generated"):
    row = {
        "row_id": row_id, "user_prompt": prompt, "input_atoms_struct": _struct(),
        "candidates": candidates, "status": status,
    }
    row["task_metadata"] = task_metadata(task, row)
    return row


def _relax(atoms):
    return atoms.copy(), float(atoms.get_volume()) / len(atoms)


def test_task_selection_and_composition_never_use_target():
    record = {
        "row_id": "doping_strain-x-dV_+12.00pct",
        "user_prompt": "<atoms>\nReplace the Si sublattice with Ge in this material",
        "input_atoms_struct": _struct(), "atoms_struct": {"elements": ["C", "C"]},
    }
    meta = task_metadata("strain", record)
    assert meta == {"donor": "Si", "dopant": "Ge", "target_dv_pct": 12.0}
    assert conditioned_numbers("strain", record, meta) == [32, 8]
    record["atoms_struct"] = {"elements": ["H", "He", "Li"]}
    assert conditioned_numbers("strain", record, meta) == [32, 8]
    assert task_metadata("atomtxt", {"row_id": "x-band_gap-higher", "user_prompt": "x"}) is None
    rows = [("s", "1", {"record": record})]
    assert len(select_rows(rows, "strain", seed=0, max_rows=0)) == 1
    with pytest.raises(ValueError, match="Duplicate"):
        select_rows(rows * 2, "strain", seed=0, max_rows=0)


def test_stratified_selection_is_fixed_and_requires_every_cell():
    rows = [
        ("shard", str(i), {"record": {
            "row_id": f"{i}-{prop}-{direction}", "user_prompt": "edit",
        }})
        for prop in ("formation_energy", "density", "volume")
        for direction in ("higher", "lower") for i in range(3)
    ]
    selected = select_rows(rows, "atomtxt", seed=7, max_rows=0, rows_per_cell=2)
    assert len(selected) == 12
    assert selected == select_rows(rows[::-1], "atomtxt", seed=7, max_rows=0, rows_per_cell=2)
    assert all(
        sum(row[-1] == {"property": prop, "direction": direction} for row in selected) == 2
        for prop in ("formation_energy", "density", "volume") for direction in ("higher", "lower")
    )
    with pytest.raises(ValueError, match="Not enough eligible rows"):
        select_rows(rows, "atomtxt", seed=7, max_rows=0, rows_per_cell=4)
    with pytest.raises(ValueError, match="cannot be combined"):
        select_rows(rows, "atomtxt", seed=7, max_rows=2, rows_per_cell=2)


@pytest.mark.parametrize(("prop", "direction", "expected"), [
    ("formation_energy", "higher", True), ("formation_energy", "lower", False),
    ("density", "higher", False), ("density", "lower", True),
    ("volume", "higher", True), ("volume", "lower", False),
])
def test_directional_cells_and_failed_candidate_denominators(prop, direction, expected):
    row = _row("atomtxt", f"example-{prop}-{direction}", "<atoms>\nedit", [_cif()])
    failed = _row("atomtxt", f"failed-{prop}-{direction}", "<atoms>\nedit", [], "cache_excluded")
    cells, _ = score("atomtxt", [row, failed], 1, _relax)
    assert cells[f"{prop}_{direction}"] == {
        "expected": 2, "success": int(expected), "rate": int(expected) / 2,
    }


def test_polymorph_requires_distinct_same_composition_and_lower_energy():
    row = _row("polymorph", "poly", "<atoms>\nedit", [_cif(scale=4)])

    def relax(atoms):
        return atoms.copy(), -float(atoms.get_volume()) / len(atoms)

    assert score_row("polymorph", row, 1, relax)[0]["success"]
    row["candidates"] = [_cif(symbols=("Si", "Ge"), scale=4)]
    assert not score_row("polymorph", row, 1, relax)[0]["success"]


def test_doping_and_strain_reject_naive_relabel():
    prompt = "<atoms>\nReplace the Si sublattice with Ge in this material"
    row = _row("doping", "doping", prompt, [_cif(symbols=("Ge", "O"), scale=5, position=.5, distorted=False)])
    assert not score_row("doping", row, 1, None)[0]["success"]
    row["candidates"] = [_cif(symbols=("Ge", "O"))]
    assert score_row("doping", row, 1, None)[0]["success"]
    strain = _row("strain", "dV_+936.80pct", prompt, row["candidates"])
    result = score_row("strain", strain, 1, _relax)[0]
    assert result["volume_match"] and result["success"]
    strain["row_id"] = "dV_-20.00pct"
    strain["task_metadata"] = task_metadata("strain", strain)
    assert not score_row("strain", strain, 1, _relax)[0]["success"]


def test_invalid_and_missing_candidates_are_failures():
    row = _row("atomtxt", "x-volume-higher", "edit", ["not a CIF", ""])
    result = score_row("atomtxt", row, 2, _relax)
    assert len(result) == 2 and not any(item["success"] for item in result)
    assert "CIF" in result[0]["reason"]


def test_incomplete_generation_file_is_rejected(tmp_path):
    path = tmp_path / "outputs.jsonl"
    path.write_text(json.dumps({
        "type": "header", "format": "prism-alm-bench-generations-v1",
        "task": "doping", "num_samples": 1, "selected_rows": 1,
    }) + "\n")
    with pytest.raises(ValueError):
        load_generations(path)


def test_scorer_cli_uses_saved_candidates_and_counts_failed_rows(tmp_path, monkeypatch):
    import applications.omnimodal.score_alm_bench as scorer

    prompt = "<atoms>\nReplace the Si sublattice with Ge in this material"
    generated = _row("doping", "doping-1", prompt, [_cif(symbols=("Ge", "O"))])
    failed = _row("doping", "doping-2", prompt, [], "cache_excluded")
    path = tmp_path / "outputs.jsonl"
    lines = [
        {"type": "header", "format": "prism-alm-bench-generations-v1",
         "task": "doping", "num_samples": 1, "selected_rows": 2},
        {"type": "row", **generated}, {"type": "row", **failed},
        {"type": "footer", "rows": 2},
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    result_path = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["score", "--generations", str(path), "--output", str(result_path)])
    scorer.main()
    result = json.loads(result_path.read_text())
    assert result["cells"]["doping"] == {"expected": 2, "success": 1, "rate": .5}
    assert result["records"]["doping"][1]["candidates"][0]["reason"] == "cache_excluded"
    assert not result["all_cells_present"]


def test_scoring_cli_writes_failure_inclusive_cells(tmp_path, monkeypatch):
    import applications.omnimodal.score_alm_bench as scorer

    row = _row("atomtxt", "x-volume-higher", "edit", [_cif()])
    path = tmp_path / "outputs.jsonl"
    header = {
        "type": "header", "format": "prism-alm-bench-generations-v1",
        "task": "atomtxt", "num_samples": 1, "selected_rows": 1,
    }
    path.write_text("\n".join(json.dumps(item) for item in (
        header, {"type": "row", **row}, {"type": "footer", "rows": 1},
    )) + "\n")
    potential = tmp_path / "potential"
    potential.write_bytes(b"synthetic potential")
    result = tmp_path / "scores.json"
    monkeypatch.setattr(scorer, "MatterSimRelaxer", lambda path, device: _relax)
    monkeypatch.setattr(sys, "argv", [
        "score_alm_bench", "--generations", str(path), "--potential", str(potential),
        "--output", str(result),
    ])
    scorer.main()
    scored = json.loads(result.read_text())
    assert scored["cells"]["volume_higher"] == {"expected": 1, "success": 1, "rate": 1.0}
    assert scored["records"]["atomtxt"][0]["row_id"] == "x-volume-higher"


def test_scorer_combines_all_nine_table_cells(tmp_path, monkeypatch):
    import applications.omnimodal.score_alm_bench as scorer

    prompt = "<atoms>\nReplace the Si sublattice with Ge in this material"
    data = {
        "atomtxt": [_row("atomtxt", f"x-{prop}-{direction}", "edit", [_cif()])
                    for prop in ("formation_energy", "density", "volume")
                    for direction in ("higher", "lower")],
        "polymorph": [_row("polymorph", "poly", "edit", [_cif()])],
        "doping": [_row("doping", "doping", prompt, [_cif(symbols=("Ge", "O"))])],
        "strain": [_row("strain", "dV_+936.80pct", prompt, [_cif(symbols=("Ge", "O"))])],
    }
    files = []
    for task, rows in data.items():
        path = tmp_path / f"{task}.jsonl"
        lines = [
            {"type": "header", "format": "prism-alm-bench-generations-v1",
             "task": task, "num_samples": 1, "selected_rows": len(rows)},
            *({"type": "row", **row} for row in rows), {"type": "footer", "rows": len(rows)},
        ]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        files.append(str(path))
    potential = tmp_path / "potential"
    potential.write_bytes(b"fixture")
    output = tmp_path / "table.json"
    monkeypatch.setattr(scorer, "MatterSimRelaxer", lambda *_: _relax)
    monkeypatch.setattr(sys, "argv", ["score", "--generations", *files, "--potential",
                                    str(potential), "--output", str(output)])
    scorer.main()
    result = json.loads(output.read_text())
    assert result["all_cells_present"] and len(result["cells"]) == 9
    assert all(cell["expected"] == 1 for cell in result["cells"].values())


def test_generation_conditions_on_input_not_gold(monkeypatch, tmp_path):
    import applications.omnimodal.generate_alm_bench as generator

    record = {
        "row_id": "poly", "user_prompt": "<atoms>\nedit", "assistant_anchor": "",
        "input_atoms_struct": _struct(), "atoms_struct": {"elements": ["H", "He"]},
    }
    sample = {"record": record, "source": "official", "source_index": 0}
    selected = select_rows([(tmp_path / "shard", "0", sample)], "polymorph", seed=0, max_rows=0)
    monkeypatch.setattr(generator, "format_alm_edit_prompt", lambda *a, **k: {"text": torch.tensor([1])})

    class Model:
        backbone_tokenizer = object()
        config = SimpleNamespace(max_crystal_atoms=10, max_merged_seq_length=100)

        def predict(self, inputs, requested_outputs, decoder_kwargs):
            assert decoder_kwargs["crystal"]["atomic_numbers"] == [14, 8]
            assert "crystal_target" not in inputs
            return SimpleNamespace(predictions={"crystal": [_cif()]})

    rows = list(generate(Model(), selected, {("shard", "0"): torch.ones(2, 256)},
                         task="polymorph", device=torch.device("cpu"), num_samples=1,
                         diffusion_steps=1, guidance_scale=0.5))
    assert rows[0]["status"] == "generated"
    assert "atoms_struct" not in rows[0]


def test_released_generation_uses_same_input_and_output_format(tmp_path):
    record = {
        "row_id": "poly", "user_prompt": "<atoms>\nedit", "assistant_anchor": "",
        "input_atoms_struct": _struct(), "atoms_struct": {"elements": ["H", "He"]},
    }
    sample = {"record": record, "source": "official", "source_index": 0}
    selected = select_rows([(tmp_path / "shard", "0", sample)], "polymorph", seed=0, max_rows=0)

    class Released:
        def generate_edit(self, row, crystal, numbers, num_samples):
            assert row["user_prompt"] == "<atoms>\nedit"
            assert set(row) == {"user_prompt"}
            assert numbers == [14, 8] and crystal.shape == (2, 256) and num_samples == 1
            return [_cif()]

    rows = list(generate(Released(), selected, {("shard", "0"): torch.ones(2, 256)},
                         task="polymorph", device=torch.device("cpu"), num_samples=1,
                         diffusion_steps=1, guidance_scale=0.5, released=True))
    assert rows[0]["status"] == "generated" and len(rows[0]["candidates"]) == 1
