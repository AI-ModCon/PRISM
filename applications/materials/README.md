# ALM WebDataset staging

`convert_alm_to_webdataset.py` packages locally downloaded ALM sources as
WebDataset tar shards. It produces **source-record staging data**, not
PRISM-ready training examples: prompts, task selection, atom encodings, target
structures and loss masks still need to be constructed. PRISM does not yet
have the crystal data and decoder routes described in the
[joint interference plan](../../docs/applications/omnimodal_joint_interference_plan.md).

Install `pyarrow`, `ijson`, and `openpyxl` in the Python environment
(`python -m pip install pyarrow ijson openpyxl`), then run:

```bash
python applications/materials/convert_alm_to_webdataset.py \
  --data-root /path/to/data --output /path/to/output \
  --family generation --samples-per-shard 10000
python applications/materials/convert_alm_to_webdataset.py \
  --data-root /path/to/data --output /path/to/output \
  --family understanding --samples-per-shard 10000 --allow-incomplete
```

Omit `--allow-incomplete` to require all 30 LLM4Mat CSVs. No other source
inputs are optional. A bucket is published only after it finishes; an
interrupted bucket remains at `<bucket>.incomplete`. Existing outputs are
never overwritten. To incorporate subsequently downloaded files, run into a
new output directory.

Each `<family>/<bucket>/<split>/shard-*.tar` contains `<key>.json` files with
`source` (relative to the data root), `source_index` (zero-based), and
`record` (the source row). Non-finite Parquet values become JSON `null`; CSV
fields remain strings. MaScQA records are the upstream question/scoresheet
join, and their indices refer to the joined rows. The per-bucket `manifest.json` lists sample counts,
source files, shards, missing LLM4Mat inputs and whether source inputs are
complete. `training_ready` is always false.

CAMEL ZIP archives are preferred when present; `source` then identifies an
archive member as `relative/archive.zip!member.json`. If an archive is absent,
the corresponding extracted directory is used instead.

The generation buckets preserve the seven published ALM-Bench training
parquets and their five separate `eval` parquets. The understanding
`describe` and `property_apps` buckets are two views of the same available
LLM4Mat and GPT-Narratives source rows; they are **not yet task-filtered or
formatted**, and should not be counted as separate examples until task
selection is implemented. LLM4Mat train/validation/test filenames are
preserved. GPT-Narratives has no split assigned here and is under
`unspecified`.

CAMEL and arXiv use the upstream Stage-2 seed-42 split of 500 validation
records, and MaScQA uses the upstream topic-stratified 20% validation split.
The arXiv source is the entire downloaded JARVIS corpus, not a verified
reproduction of the paper's 375,571-row selection. CAMEL likewise includes all
downloaded chemistry and physics records, not a verified reproduction of the
paper's approximately 37,000 rows. Counts can therefore differ from the
paper. GPT-Narratives contains `gpt_explanation` and other
potentially reasoning-bearing fields; these source-preserving shards are not
filtered to the plan's no-reasoning-trace restriction. Do not use them
directly for that experiment. Source datasets and generation/understanding
buckets may overlap: audit structure and text overlap, and define splits,
before training or evaluating.
