"""Convert BacBench tasks into prompt/response records for a reasoning language model.

BacBench (github.com/macwiatrak/Bacbench) scores *embeddings*. Here each labelled item becomes a yes/no question
that the model answers while reasoning, with the sequences passed as modalities (DNA through NT, protein through
ESM3, each followed by its projector) instead of text.

    python applications/bioreason/helpers/bacbench_prompts.py --out <dir> \
        [--tasks essential_genes,operon,ppi] [--splits test] [--modalities dna,protein,dna+protein] \
        [--max-per-genome 200] [--hints product] [--seed 0] [--limit 0]

One JSONL file per (task, modality variant, split): ``<out>/<task>__<variant>__<split>.jsonl``, plus
``<out>/summary.json``. Record fields:

    id, task, split, variant, genome, organism
    system, user          text; sequences are placeholders ``<<DNA:1>>``, ``<<PROTEIN:2>>`` (1-based) that the
                          loader replaces with the modality slot tokens
    modalities            {"dna": [seq, ...], "protein": [seq, ...]} in placeholder order
    response              gold reply, ``<answer>yes</answer>`` / ``<answer>no</answer>`` (BacBench has no reasoning
                          traces, so the response is the answer only)
    answer, label         "yes"/"no" and 1/0
    meta                  gene names, products, coordinates, lengths. Never shown to the model unless --hints says so.

Tasks
    essential_genes   one gene: is it essential (DEG labels)?                      scored per genome by AUROC/AUPRC
    operon            two adjacent genes: same operon (long-read RNA-seq)?          scored per strain by AUROC/AUPRC
    ppi               two proteins of one genome: do they interact (STRING>=0.6)?   protein only

Sequence handling follows BacBench's ``embed_dna.get_dna_seq``: 128 bp upstream of the start on the + strand (or
downstream of the end on the - strand), upper case, no reverse complement. Sequences are not truncated here; the
model applies its own limits (1024 NT tokens, 1024 residues), recorded in ``meta`` as ``dna_len``/``protein_len``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict

PROMOTER_LEN = 128
PPI_THRESHOLD = 600  # STRING combined score >= 0.6, BacBench's default

VARIANTS = ("dna", "protein", "dna+protein")
TASKS = ("essential_genes", "operon", "ppi")
HINTS = ("product", "gene_name", "strand", "distance")

DATASETS = {
    ("essential_genes", "dna"): "macwiatrak/bacbench-essential-genes-dna",
    ("essential_genes", "protein"): "macwiatrak/bacbench-essential-genes-protein-sequences",
    ("operon", "dna"): "macwiatrak/operon-identification-long-read-rna-sequencing-dna",
    ("operon", "protein"): "macwiatrak/operon-identification-long-read-rna-sequencing-protein-sequences",
    ("ppi", "protein"): "macwiatrak/bacbench-ppi-stringdb-protein-sequences-small",
}

SYSTEM = (
    "You are a scientific assistant specialized in bacterial genomics. You are given sequences from a bacterial "
    "genome, passed as DNA and/or protein embeddings. Reason step by step about what the sequences encode and what "
    "that implies for the question, then give your final answer as <answer>yes</answer> or <answer>no</answer>."
)

_SLOT_NAMES = {"dna": "DNA", "protein": "PROTEIN"}


def slot(kind: str, i: int) -> str:
    return f"<<{_SLOT_NAMES[kind]}:{i}>>"


# ---------------------------------------------------------------- sequence helpers


def norm_strand(s) -> str:
    if s in ("+", "-"):
        return s
    return "+" if float(s) > 0 else "-"


def gene_dna(contig: str, start: int, end: int, strand: str, promoter_len: int = PROMOTER_LEN) -> str:
    """Mirror of ``bacbench.modeling.embed_dna.get_dna_seq`` (1-based inclusive coordinates)."""
    n = len(contig)
    if strand == "+":
        a, b = max(1, start - promoter_len), min(n, end)
    else:
        a, b = max(1, start), min(n, end + promoter_len)
    return contig[a - 1 : b].upper()


def _get(lst, i):
    return lst[i] if lst is not None and i < len(lst) else None


# ---------------------------------------------------------------- genes from the HF rows


def genes_of_row(dna_row: dict | None, prot_row: dict | None) -> list[list[dict]]:
    """Per-contig gene dicts, joining the DNA and protein rows of one genome by contig and gene index.

    Either row may be None (single-modality task). Where both exist and carry ``protein_id``, a mismatch at an
    index drops that gene's second modality rather than silently pairing the wrong sequences.
    """
    base = dna_row if dna_row is not None else prot_row
    contigs = []
    for c in range(len(base["start"])):
        genes = []
        for g in range(len(base["start"][c])):
            gene = {
                "contig": c,
                "idx": g,
                "start": int(base["start"][c][g]),
                "end": int(base["end"][c][g]),
                "strand": norm_strand(base["strand"][c][g]),
                "gene_name": _get(base.get("gene_name", [None] * (c + 1))[c], g),
                "product": _get(base.get("product", [None] * (c + 1))[c], g),
                "locus_tag": _get(base.get("locus_tag", [None] * (c + 1))[c], g),
                "protein_id": _get(base.get("protein_id", [None] * (c + 1))[c], g),
                "dna": None,
                "protein": None,
            }
            if dna_row is not None:
                gene["dna"] = gene_dna(dna_row["dna_sequence"][c], gene["start"], gene["end"], gene["strand"])
            if prot_row is not None:
                same = dna_row is None or _get(prot_row.get("protein_id", [None] * (c + 1))[c], g) == gene["protein_id"]
                if same:
                    gene["protein"] = _get(prot_row["protein_sequence"][c], g)
            genes.append(gene)
        contigs.append(genes)
    return contigs


# ---------------------------------------------------------------- prompt text


def _hint_line(gene: dict, hints: set[str], label: str) -> list[str]:
    out = []
    if "gene_name" in hints and gene.get("gene_name"):
        out.append(f"{label} gene name: {gene['gene_name']}")
    if "product" in hints and gene.get("product"):
        out.append(f"{label} annotated product: {gene['product']}")
    if "strand" in hints:
        out.append(f"{label} strand: {gene['strand']}")
    return out


def _seq_block(genes: list[dict], labels: list[str], variant: str) -> tuple[list[str], dict]:
    """Text lines plus the modality payload for the genes in ``genes`` under ``variant``."""
    lines, mods = [], {"dna": [], "protein": []}
    for gene, label in zip(genes, labels, strict=True):
        if "dna" in variant:
            mods["dna"].append(gene["dna"])
            lines.append(f"{label} DNA: {slot('dna', len(mods['dna']))}")
        if "protein" in variant:
            mods["protein"].append(gene["protein"])
            lines.append(f"{label} protein: {slot('protein', len(mods['protein']))}")
    return lines, mods


def _usable(genes: list[dict], variant: str) -> bool:
    return all((("dna" not in variant) or g["dna"]) and (("protein" not in variant) or g["protein"]) for g in genes)


def _record(task, split, variant, genome, organism, uid, user_lines, mods, label, meta) -> dict:
    ans = "yes" if label else "no"
    return {
        "id": uid, "task": task, "split": split, "variant": variant, "genome": genome, "organism": organism,
        "system": SYSTEM, "user": "\n".join(user_lines), "modalities": mods,
        "response": f"<answer>{ans}</answer>", "answer": ans, "label": int(label), "meta": meta,
    }


def _meta(genes: list[dict], **extra) -> dict:
    return {
        "genes": [
            {k: g[k] for k in ("contig", "idx", "start", "end", "strand", "gene_name", "product", "locus_tag", "protein_id")}
            for g in genes
        ],
        "dna_len": [len(g["dna"]) if g["dna"] else 0 for g in genes],
        "protein_len": [len(g["protein"]) if g["protein"] else 0 for g in genes],
        **extra,
    }


# ---------------------------------------------------------------- task builders (one genome row -> records)


def essential_records(genome, organism, contigs, split, variant, hints, rows_out):
    q = (f"Question: Is this gene essential for the growth of {organism} under standard laboratory conditions? "
         "Reason step by step, then answer yes or no inside <answer></answer> tags.")
    for genes in contigs:
        for gene in genes:
            label = gene.get("label")
            if label is None or not _usable([gene], variant):
                continue
            seq_lines, mods = _seq_block([gene], ["Gene"], variant)
            lines = [f"Organism: {organism}", *seq_lines, *_hint_line(gene, hints, "Gene"), "", q]
            uid = f"essential_genes/{split}/{genome}/{gene['contig']}:{gene['idx']}/{variant}"
            rows_out.append(_record("essential_genes", split, variant, genome, organism, uid, lines, mods, label, _meta([gene])))


def operon_records(genome, organism, contigs, split, variant, hints, rows_out, operons):
    q = (f"Question: Are Gene A and Gene B, adjacent on the chromosome of {organism}, part of the same operon "
         "(transcribed together as one mRNA)? Reason step by step, then answer yes or no inside <answer></answer> tags.")
    for c, genes in enumerate(contigs):
        n = len(genes)
        if n < 2:
            continue
        labels = [0] * (n - 1)
        for op in operons[c]:  # same rule as BacBench: every adjacent pair between min and max index is positive
            for i in range(min(op), max(op)):
                labels[i] = 1
        for i in range(n - 1):
            a, b = genes[i], genes[i + 1]
            if not _usable([a, b], variant):
                continue
            seq_lines, mods = _seq_block([a, b], ["Gene A", "Gene B"], variant)
            extra = _hint_line(a, hints, "Gene A") + _hint_line(b, hints, "Gene B")
            dist = b["start"] - a["end"]
            if "distance" in hints:
                extra.append(f"Intergenic distance (bp): {dist}")
            lines = [f"Organism: {organism}", *seq_lines, *extra, "", q]
            uid = f"operon/{split}/{genome}/{c}:{i}/{variant}"
            rows_out.append(_record("operon", split, variant, genome, organism, uid, lines, mods, labels[i],
                                    _meta([a, b], intergenic_bp=dist, same_strand=a["strand"] == b["strand"])))


def ppi_records(genome, organism, contigs, split, variant, hints, rows_out, pair_labels, max_pairs, rng):
    q = (f"Question: Do Protein A and Protein B from {organism} interact (physically or as part of the same "
         "functional complex)? Reason step by step, then answer yes or no inside <answer></answer> tags.")
    pairs = []
    for c, genes in enumerate(contigs):
        for a, b, score in pair_labels[c]:
            if a < len(genes) and b < len(genes) and a != b:
                pairs.append((c, int(a), int(b), int(score)))
    if max_pairs and len(pairs) > max_pairs:
        pairs = rng.sample(pairs, max_pairs)
    for c, a, b, score in pairs:
        ga, gb = contigs[c][a], contigs[c][b]
        if not _usable([ga, gb], variant):
            continue
        seq_lines, mods = _seq_block([ga, gb], ["Protein A", "Protein B"], variant)
        lines = [f"Organism: {organism}", *seq_lines, *_hint_line(ga, hints, "Protein A"), *_hint_line(gb, hints, "Protein B"), "", q]
        uid = f"ppi/{split}/{genome}/{c}:{a}-{b}/{variant}"
        rows_out.append(_record("ppi", split, variant, genome, organism, uid, lines, mods, score >= PPI_THRESHOLD,
                                _meta([ga, gb], string_score=score)))


# ---------------------------------------------------------------- dataset plumbing


def _load(task: str, kind: str, split: str, streaming: bool = False):
    from datasets import load_dataset

    name = DATASETS.get((task, kind))
    if name is None:
        return None
    try:
        return load_dataset(name, split=split, streaming=streaming)
    except ValueError:  # split missing (operon is test-only)
        return None


def _subsample(records: list[dict], per_genome: int, rng: random.Random) -> list[dict]:
    if not per_genome:
        return records
    by = defaultdict(list)
    for r in records:
        by[r["genome"]].append(r)
    out = []
    for g in sorted(by):
        rs = by[g]
        out.extend(rs if len(rs) <= per_genome else rng.sample(rs, per_genome))
    return out


def build(task: str, split: str, variant: str, hints: set[str], max_per_genome: int, seed: int, limit: int) -> list[dict]:
    rng = random.Random(seed)
    need_dna = "dna" in variant
    need_prot = "protein" in variant
    out: list[dict] = []
    if task == "ppi":
        if need_dna:
            return out  # the STRING dataset ships protein sequences only
        prot = _load("ppi", "protein", split, streaming=True)
        if prot is None:
            return out
        for r in prot:
            contigs = genes_of_row(None, _ppi_as_contigs(r))
            organism = r["strain_name"]
            recs: list[dict] = []
            ppi_records(r["strain_name"], organism, contigs, split, variant, hints, recs, _ppi_labels(r),
                        max_per_genome, rng)
            out.extend(recs)
            if limit and len(out) >= limit:
                break
        return out[:limit] if limit else out
    dna = _load(task, "dna", split) if need_dna else None
    prot = _load(task, "protein", split) if need_prot else None
    base = dna if dna is not None else prot
    if base is None:
        return out
    if dna is not None and prot is not None and len(dna) != len(prot):
        raise ValueError(f"{task}/{split}: DNA and protein datasets have different numbers of genomes")
    for i, row in enumerate(base):
        key = row.get("genome_name") or row.get("strain_name")
        drow = row if dna is not None else None
        prow = prot[i] if prot is not None else None
        if dna is not None and prow is not None and (prow.get("genome_name") or prow.get("strain_name")) != key:
            raise ValueError(f"{task}/{split}: row {i} genome mismatch between DNA and protein datasets")
        contigs = genes_of_row(drow, prow)
        organism = row["strain_name"]
        genome = key
        recs: list[dict] = []
        if task == "essential_genes":
            for c, genes in enumerate(contigs):
                for g, gene in enumerate(genes):
                    gene["label"] = int(row["essential"][c][g])
            essential_records(genome, organism, contigs, split, variant, hints, recs)
        else:
            operon_records(genome, organism, contigs, split, variant, hints, recs, row["operon_prot_indices"])
        out.extend(_subsample(recs, max_per_genome, rng))
        if limit and len(out) >= limit:
            break
    return out[:limit] if limit else out


def _ppi_as_contigs(r: dict) -> dict:
    """The PPI rows have no gene-name columns; give them the shape ``genes_of_row`` expects."""
    return {"start": r["start"], "end": r["end"], "strand": r["strand"], "protein_sequence": r["protein_sequence"],
            "protein_id": r.get("protein_names"), "locus_tag": r.get("protein_names")}


def _ppi_labels(r: dict) -> list[list[tuple]]:
    return [[tuple(t) for t in contig] for contig in r["labels"]]


def summarize(records: list[dict]) -> dict:
    n = len(records)
    pos = sum(r["label"] for r in records)
    genomes = {r["genome"] for r in records}
    dl = [max(r["meta"]["dna_len"]) for r in records if r["modalities"]["dna"]]
    pl = [max(r["meta"]["protein_len"]) for r in records if r["modalities"]["protein"]]
    return {
        "n": n, "positives": pos, "pos_rate": round(pos / n, 4) if n else None, "genomes": len(genomes),
        "dna_over_6kb": sum(x > 6144 for x in dl), "protein_over_1024": sum(x > 1024 for x in pl),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--splits", default="test")
    ap.add_argument("--modalities", default=",".join(VARIANTS))
    ap.add_argument("--max-per-genome", type=int, default=0, help="seeded cap on items per genome/strain (0 = all)")
    ap.add_argument("--hints", default="", help=f"comma list from {HINTS}: text the model may use. Default none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many records per file (smoke runs)")
    a = ap.parse_args()
    hints = {h for h in a.hints.split(",") if h}
    bad = hints - set(HINTS)
    if bad:
        raise SystemExit(f"unknown hints {sorted(bad)}; choose from {HINTS}")
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for task in a.tasks.split(","):
        for split in a.splits.split(","):
            for variant in a.modalities.split(","):
                recs = build(task, split, variant, hints, a.max_per_genome, a.seed, a.limit)
                if not recs:
                    print(f"[bacbench] {task}/{variant}/{split}: no records")
                    continue
                path = os.path.join(a.out, f"{task}__{variant}__{split}.jsonl")
                with open(path, "w") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                summary[os.path.basename(path)] = {**summarize(recs), "hints": sorted(hints)}
                print(f"[bacbench] {path}: {summary[os.path.basename(path)]}")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
