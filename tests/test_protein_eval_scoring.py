"""Scoring helpers of eval_protein_aurora.py (pure Python: no model, no GPU)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "applications", "bioreason"))

import eval_protein_aurora as ev  # noqa: E402

OBO = """[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0005488
namespace: molecular_function
is_a: GO:0003674

[Term]
id: GO:0005515
namespace: molecular_function
is_a: GO:0005488

[Term]
id: GO:0008150
namespace: biological_process

[Term]
id: GO:0009987
namespace: biological_process
is_a: GO:0008150

[Term]
id: GO:0099999
namespace: molecular_function
is_obsolete: true
"""


def _go(tmp_path):
    p = tmp_path / "t.obo"
    p.write_text(OBO)
    return ev.load_go(str(p))


def test_propagation_and_aspects(tmp_path):
    aspect, anc = _go(tmp_path)
    assert anc("GO:0005515") == {"GO:0005515", "GO:0005488", "GO:0003674"}
    assert aspect["GO:0009987"] == "BP" and aspect["GO:0005515"] == "MF"
    assert "GO:0099999" not in aspect  # obsolete


def test_perfect_partial_and_empty_predictions(tmp_path):
    aspect, anc = _go(tmp_path)
    row = {"go_mf": ["GO:0003674", "GO:0005488", "GO:0005515"], "go_bp": None, "go_cc": None}
    perfect = ev.score_prediction("answer GO:0005515", row, aspect, anc)  # ancestors are propagated
    assert perfect["MF"]["f1"] == 1.0 and "BP" not in perfect
    partial = ev.score_prediction("GO:0005488", row, aspect, anc)  # right term, misses the leaf
    assert partial["MF"]["prec"] == 1.0 and 0 < partial["MF"]["rec"] < 1
    empty = ev.score_prediction("no terms here", row, aspect, anc)
    assert empty["MF"]["f1"] == 0.0 and empty["MF"]["prec"] is None
    wrong_aspect = ev.score_prediction("GO:0009987", row, aspect, anc)  # a BP term cannot score on MF
    assert wrong_aspect["MF"]["f1"] == 0.0


def test_roots_are_not_scored(tmp_path):
    aspect, anc = _go(tmp_path)
    row = {"go_mf": ["GO:0003674"], "go_bp": None, "go_cc": None}  # only the root: nothing to score
    assert ev.score_prediction("GO:0003674", row, aspect, anc) == {}


def test_summary_and_views():
    s = ev.summarize_scores([{"MF": {"prec": 1.0, "rec": 0.5, "f1": 2 / 3}}, {"MF": {"prec": None, "rec": 0.0, "f1": 0.0}}])
    assert s["MF"]["n"] == 2 and abs(s["MF"]["mean_f1"] - 1 / 3) < 1e-9 and s["MF"]["coverage"] == 0.5
    assert ev.split_views("think</think> GO:0000001")["answer"].strip() == "GO:0000001"
    assert ev.split_views("never closed GO:0000001")["answer"] == ""


def test_test_split_string_annotations_become_lists():
    row = ev._normalize({"go_mf": "['GO:0003674', 'GO:0005488']", "go_bp": None, "go_cc": []})
    assert row["go_mf"] == ["GO:0003674", "GO:0005488"] and row["go_bp"] is None and row["go_cc"] is None
