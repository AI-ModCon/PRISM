# Protein eval and modality ablations (BioReason-Pro data)

`applications/bioreason/eval_protein_aurora.py`, launched by `scripts/eval/submit_eval_protein_aurora.sh`
(one node: tile 0 runs NLL, each further tile one generation mode). Compare runs with
`helpers/protein_eval_report.py name=<dir> ... --baseline <baseline.json>`.

## What is measured
| Task | Data | Metric |
|---|---|---|
| `nll` | SFT validation split (reasoning + answer given) | token-weighted NLL over the whole assistant turn and over the final answer only |
| `gen` | held-out test split, greedy, 2048 new tokens | per-aspect mean per-protein F1 of the GO terms in the completion (propagated to ancestors, roots excluded), on the whole completion and on the text after `</think>` |
| `baseline` | test split, no model | the same F1 for the GO-GPT terms already in the prompt (`go_pred`); ground truth scores 1.0 as a check |

Proteins are a fixed seeded subset (default 150 for NLL, 60 for generation), identical across checkpoints.
Proteins whose training-format text exceeds 3,072 tokens are skipped in NLL, as in training.

## Ablations (inputs only; targets stay real)
`protein`: real, shuffled (another protein's sequence), blank (poly-G). `go_graph`: real or zero (GO tokens
replaced by zeros). `hints`: all, `no_gopred`, or `none` (also drops InterPro and PPI text). Mode names in
`MODES`, e.g. `protein_blank`, `go_zero`, `no_protein_go`, `nohint_protein_shuffled`.

## Reading the results
- The prompt contains GO-GPT's predicted terms, which score F1 0.675 overall when copied (MF 0.74, BP 0.54,
  CC 0.75, 300 test proteins). A model that copies them needs no protein, so with hints on, a small
  protein ablation effect does not prove the protein is unused. The `nohint_*` modes remove that shortcut.
- A modality is used if ablating it raises NLL (`d_real` > 0) or lowers F1. Real-vs-shuffled isolates
  sequence content from the mere presence of ESM3 tokens; real-vs-blank is the larger removal.
- Stage A checkpoints hold no backbone: pass the M0 checkpoint as `BASE_CKPT`.
- Limits: 60 generated proteins per mode is a small sample; differences of a few F1 points are within noise.
  Greedy decoding only. IA-weighted F and the official `cafaeval` package are not used (not installed).

## Official CAFA-evaluator scoring

`applications/bioreason/helpers/cafa_score.py` scores saved `gen_<mode>.json` files (no model, no GPU) with
`cafaeval` 1.3.0, the package BioReason-Pro's `evals/cafa_evals.py` uses.

```
source $PRISM_VENV/bin/activate; export HF_HUB_OFFLINE=1
python applications/bioreason/helpers/cafa_score.py a1=<dir> b1=<dir> --out report.md   # both text views
```

- **Install:** `pip install --no-deps --target /flare/ModCon/abalaji/cache/pylibs cafaeval`; the script adds that
  directory (`$CAFAEVAL_PATH`) to `sys.path`, so the shared venv is untouched.
- **Protocol (matches BioReason-Pro):** every `GO:#######` in the completion is a prediction with score 1.0;
  `norm='cafa'` (precision over proteins with a prediction, recall over all), `prop='max'`, `is_a`+`part_of`.
  One score level means one operating point, so "Fmax" is a single F-measure, not a threshold sweep.
- **IA weights:** computed from the propagated training split (`ia_train.tsv`, built on first use): `IA(t) = -log2
  P(t | direct parents)`. CAFA's own IA comes from the full UniProt annotation database, so weighted numbers
  are an approximation and are not comparable to published weighted Fmax.
- **Rows added to every report:** `baseline/copy_gogpt` (the prompt's GO-GPT terms) and `baseline/ground_truth`
  (must be 1.000; if not, the pipeline is wrong).
- **Not matched:** the paper's `common_proteins.txt` exclusion list, and its full 8,630-protein test set (we score
  the proteins that were generated, 60 per mode). Terms written as names without `GO:` identifiers still count
  as no prediction, so the no-hint modes stay uninformative until a name-based matcher exists.
