"""BioReason-Pro prompt port: parity with the reference implementation and its edge cases."""

import importlib.util
import os
import sys

import pytest
from src.data.bioreason_pro_prompt import build_prompt, uniprot_answer

ROW = {
    "organism": "Rattus norvegicus (Rat)", "protein_function": "Not known", "interpro_formatted": "- IPR1: x",
    "ppi_formatted": "", "go_pred": "MF: GO:1", "go_mf": ["GO:1"], "go_cc": None, "go_bp": ["GO:2"],
    "reasoning": "because", "final_answer": "- Functional Summary: a\n- Confident GO Terms:\nMF: GO:1",
}


def test_not_known_function_tells_model_not_to_summarize():
    p = build_prompt(ROW)
    assert p["user"].endswith("Don't summarize in UniProt format.")
    assert "protein-protein interaction partners:\nNone" in p["user"]  # empty PPI renders as None
    assert "focus more on its Molecular Function, Biological Process." in p["user"]


def test_known_function_requests_summary_and_is_inserted_after_first_line():
    p = build_prompt({**ROW, "protein_function": " Demethylase. "})
    assert p["user"].endswith("Summarize in UniProt format.")
    assert p["answer"].splitlines()[:2] == ["- Functional Summary: a", "- UniProt Summary: Demethylase."]
    assert uniprot_answer(ROW).count("\n") == ROW["final_answer"].count("\n") + 1


def test_no_context_falls_back_to_plain_prompt():
    p = build_prompt({**ROW, "interpro_formatted": "", "go_pred": None})
    assert p["user"] == "Given the protein above from organism Rattus norvegicus (Rat), reason about the function of the protein."


REF = os.environ.get("BIOREASON_PRO_REF", "")  # path to a BioReason-Pro checkout; unset = skip


@pytest.mark.skipif(not os.path.isdir(REF), reason="BioReason-Pro checkout not available")
def test_matches_reference_implementation():
    """Same user/system/answer text as BioReason-Pro's own formatter (loaded by file path to avoid its deps)."""
    from unittest import mock

    sys.path.insert(0, REF)
    stubbed: list[str] = []
    mod = None
    try:
        # The reference module imports heavy deps (goatools, ...) that the formatter does not use: stub any
        # that are missing, one at a time, until the module imports.
        for _ in range(12):
            try:
                spec = importlib.util.spec_from_file_location("cafa5_load", f"{REF}/bioreason2/dataset/cafa5/load.py")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                break
            except ModuleNotFoundError as e:
                if e.name is None or e.name.split(".")[0] == "bioreason2":
                    pytest.skip(f"reference module not importable: {e}")
                for name in {e.name, e.name.split(".")[0]}:
                    sys.modules[name] = mock.MagicMock()
                    stubbed.append(name)
        else:
            pytest.skip("reference module not importable")
    finally:
        sys.path.remove(REF)
        for name in stubbed:
            sys.modules.pop(name, None)
    for row in (ROW, {**ROW, "protein_function": "Kinase.", "ppi_formatted": "- P1"}):
        ref = mod._format_reasoning_prompt(
            row, go_gpt_predictions_column="go_pred", interpro_in_prompt=True, ppi_in_prompt=True,
            add_uniprot_summary=True)["prompt"]
        got = build_prompt(row)
        assert (got["system"], got["user"], got["answer"]) == (ref["system"], ref["user"], ref["assistant_answer"])


def test_hint_dropout_blanks_only_the_prompt():
    import random

    from src.data.bioreason_pro_prompt import drop_hints

    row = {**ROW, "ppi_formatted": "A-B"}
    assert drop_hints(row, random.Random(0)) is row  # off by default
    none = drop_hints(row, random.Random(0), p_all=1.0)
    assert none["go_pred"] == none["interpro_formatted"] == none["ppi_formatted"] == ""
    assert "GO:1" not in build_prompt(none)["user"]
    assert build_prompt(none)["answer"] == build_prompt(row)["answer"]  # target untouched
    gp = drop_hints(row, random.Random(0), p_gopred=1.0)
    assert gp["go_pred"] == "" and gp["interpro_formatted"] == row["interpro_formatted"]
    rng = random.Random(1)
    n = [drop_hints(row, rng, 0.3, 0.2) for _ in range(4000)]
    assert abs(sum(r["interpro_formatted"] == "" for r in n) / 4000 - 0.3) < 0.03
    assert abs(sum(r["go_pred"] == "" and r["interpro_formatted"] != "" for r in n) / 4000 - 0.2) < 0.03
