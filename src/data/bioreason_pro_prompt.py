"""Prompt construction for BioReason-Pro rows (`wanglab/bioreason-pro-sft-reasoning-data`).

A port of BioReason-Pro's ``_format_reasoning_prompt`` for the configuration its SFT script uses
(``interpro_in_prompt``, ``ppi_in_prompt``, ``go_gpt_predictions_column=go_pred``, ``add_uniprot_summary``,
not SwissProt, aspect hints taken from which GO columns are non-empty). Source:
``BioReason-Pro/bioreason2/dataset/{prompts/cafa5.py, cafa5/load.py}``.

The protein itself is not in the text: the renderer in ``multimodal.py`` puts the ``<prot_start><prot_end>``
and ``<go_start><go_end>`` placeholders in front of the user text, where BioReason-Pro puts its protein and GO
pad tokens.
"""

from __future__ import annotations

import random

SYSTEM_PROMPT = (
    "You are a scientific assistant specialized in protein function prediction. Given a protein sequence, "
    "organism information, and additional context (InterPro domain annotations and/or initial GO term "
    "speculations), step-by-step reason about the InterPro terms, Gene Ontology (GO) terms regarding molecular "
    "function, biological process, and cellular component, protein-protein interactions (PPI), and overall "
    "function. Use the provided information as a starting point and improve upon it with deeper analysis. "
    "Provide a summary of your findings in your final answer."
)

_USER_PPI = (
    "Given the protein above from organism {organism} with the following InterPro annotations:\n{interpro_data}"
    "\n\nAnd the following protein-protein interaction partners:\n{ppi_data}"
    "\n\nAnd the following initial GO term speculations:\n{go_speculations}"
    "\n\nReason about the function of the protein{go_aspects_suffix}{uniprot_summary}"
)
_USER_PLAIN = "Given the protein above from organism {organism}, reason about the function of the protein."


def _text(x) -> str:
    return (x or "").strip() if isinstance(x, str) else ""


def uniprot_answer(row: dict) -> str:
    """final_answer with the UniProt summary line inserted after its first line (as BioReason-Pro does)."""
    lines = (row.get("final_answer") or "").split("\n")
    function = (row.get("protein_function") or "").strip()
    return lines[0] + "\n- UniProt Summary: " + function + "\n" + "\n".join(lines[1:])


def build_prompt(row: dict) -> dict[str, str]:
    """Return ``{"system", "user", "reasoning", "answer"}`` for one dataset row."""
    organism = row.get("organism") or "Unknown"
    interpro, ppi, go_pred = _text(row.get("interpro_formatted")), _text(row.get("ppi_formatted")), _text(row.get("go_pred"))
    function = _text(row.get("protein_function"))
    has_function = bool(function) and "not known" not in function.lower()
    aspects = [name for key, name in (("go_mf", "Molecular Function"), ("go_cc", "Cellular Component"),
                                      ("go_bp", "Biological Process")) if row.get(key)]
    suffix = f" and focus more on its {', '.join(aspects)}." if aspects else "."
    if interpro or go_pred:
        # The template is used whenever InterPro or GO-GPT text exists, with "None" for the missing parts.
        user = _USER_PPI.format(
            organism=organism, interpro_data=interpro or "None", ppi_data=ppi or "None",
            go_speculations=go_pred or "None", go_aspects_suffix=suffix,
            uniprot_summary=" Summarize in UniProt format." if has_function else " Don't summarize in UniProt format.",
        )
    else:
        user = _USER_PLAIN.format(organism=organism)
    return {"system": SYSTEM_PROMPT, "user": user, "reasoning": row.get("reasoning") or "", "answer": uniprot_answer(row)}


HINT_FIELDS = ("interpro_formatted", "ppi_formatted", "go_pred")


def drop_hints(row: dict, rng: random.Random, p_all: float = 0.0, p_gopred: float = 0.0) -> dict:
    """Hint dropout for training. One draw per example, so the three cases are mutually exclusive.

    With probability ``p_all`` every text hint (InterPro, PPI, GO-GPT terms) is blanked; with probability
    ``p_gopred`` only the GO-GPT terms are blanked (the answer-copying shortcut); otherwise the row is kept.
    Only the prompt changes. The reasoning trace and final answer are untouched, so the model must recover
    the GO terms from the protein and GO-graph inputs when the hints are missing.
    """
    if p_all <= 0 and p_gopred <= 0:
        return row
    u = rng.random()
    if u < p_all:
        return {**row, **{k: "" for k in HINT_FIELDS}}
    if u < p_all + p_gopred:
        return {**row, "go_pred": ""}
    return row
