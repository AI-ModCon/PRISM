"""BacBench -> prompt/response conversion: gene extraction, labels, placeholders, variants, hints."""

import importlib.util
import os
import random

BASE = os.path.join(os.path.dirname(__file__), "..", "applications", "bioreason", "helpers")
spec = importlib.util.spec_from_file_location("bacbench_prompts", os.path.join(BASE, "bacbench_prompts.py"))
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)

CONTIG = "ACGT" * 200  # 800 bp


def _dna_row():
    return {
        "genome_name": "G1", "strain_name": "Test bug", "dna_sequence": [CONTIG],
        "start": [[201, 401, 601]], "end": [[300, 500, 700]], "strand": [["+", "-", "+"]],
        "gene_name": [["a", None, "c"]], "product": [["prod a", "prod b", None]], "locus_tag": [["l1", "l2", "l3"]],
        "protein_id": [["P1", "P2", "P3"]], "essential": [[1, 0, 1]],
    }


def _prot_row(pid=("P1", "P2", "P3")):
    r = _dna_row()
    r.pop("dna_sequence")
    r["protein_sequence"] = [["MAAA", "MBBB", "MCCC"]]
    r["protein_id"] = [list(pid)]
    return r


def test_gene_dna_matches_bacbench_promoter_rule():
    # + strand: 128 bp upstream of start, up to end. - strand: from start, 128 bp downstream of end.
    plus = bp.gene_dna(CONTIG, 201, 300, "+")
    minus = bp.gene_dna(CONTIG, 201, 300, "-")
    assert len(plus) == 100 + 128 and plus == CONTIG[200 - 128 : 300]
    assert len(minus) == 100 + 128 and minus == CONTIG[200 : 300 + 128]
    assert bp.gene_dna("acgt", 1, 4, "+") == "ACGT"  # upper-cased, clipped at the contig edge


def test_essential_records_all_variants_and_placeholders():
    contigs = bp.genes_of_row(_dna_row(), _prot_row())
    for g, lab in zip(contigs[0], [1, 0, 1], strict=True):
        g["label"] = lab
    for variant, kinds in (("dna", {"dna"}), ("protein", {"protein"}), ("dna+protein", {"dna", "protein"})):
        out = []
        bp.essential_records("G1", "Test bug", contigs, "test", variant, set(), out)
        assert [r["label"] for r in out] == [1, 0, 1]
        r = out[0]
        assert {k for k, v in r["modalities"].items() if v} == kinds
        assert r["response"] == "<answer>yes</answer>" and out[1]["response"] == "<answer>no</answer>"
        assert ("<<DNA:1>>" in r["user"]) == ("dna" in kinds) and ("<<PROTEIN:1>>" in r["user"]) == ("protein" in kinds)
        # nothing from the annotation leaks into the prompt by default
        assert "prod a" not in r["user"] and "'a'" not in r["user"] and "l1" not in r["user"]


def test_hints_are_opt_in():
    contigs = bp.genes_of_row(_dna_row(), None)
    contigs[0][0]["label"] = 1
    out = []
    bp.essential_records("G1", "Test bug", contigs, "test", "dna", {"product", "gene_name"}, out)
    assert "annotated product: prod a" in out[0]["user"] and "gene name: a" in out[0]["user"]


def test_protein_id_mismatch_drops_second_modality():
    contigs = bp.genes_of_row(_dna_row(), _prot_row(pid=("P1", "XX", "P3")))
    assert contigs[0][0]["protein"] == "MAAA" and contigs[0][1]["protein"] is None
    for g in contigs[0]:
        g["label"] = 0
    out = []
    bp.essential_records("G1", "Test bug", contigs, "test", "dna+protein", set(), out)
    assert len(out) == 2  # gene 2 cannot be paired, so it is skipped rather than mispaired


def test_operon_labels_follow_bacbench_rule():
    contigs = bp.genes_of_row(_dna_row(), None)
    out = []
    # genes 0-1 form an operon, gene 2 is alone -> pairs (0,1)=1, (1,2)=0
    bp.operon_records("G1", "Test bug", contigs, "test", "dna", {"distance"}, out, [[[0, 1]]])
    assert [r["label"] for r in out] == [1, 0]
    assert len(out[0]["modalities"]["dna"]) == 2 and "<<DNA:2>>" in out[0]["user"]
    assert out[0]["meta"]["intergenic_bp"] == 401 - 300 and "Intergenic distance (bp): 101" in out[0]["user"]


def test_ppi_threshold_and_cap():
    contigs = bp.genes_of_row(None, {
        "start": [[1, 2, 3]], "end": [[2, 3, 4]], "strand": [[1, -1, 1]],
        "protein_sequence": [["MA", "MB", "MC"]], "protein_id": [["a", "b", "c"]], "locus_tag": [["a", "b", "c"]],
    })
    labels = [[(0, 1, 599), (0, 2, 600), (1, 2, 900)]]
    out = []
    bp.ppi_records("G", "Test bug", contigs, "test", "protein", set(), out, labels, 0, random.Random(0))
    assert [r["label"] for r in out] == [0, 1, 1]  # STRING >= 600 is positive
    out = []
    bp.ppi_records("G", "Test bug", contigs, "test", "protein", set(), out, labels, 2, random.Random(0))
    assert len(out) == 2
    assert bp.summarize(out)["n"] == 2
