# Omnimodal training text-length exclusions

The 2026-12-29 audit uses `tokenizers/prism-olmo-1b-omnimodal/tokenizer.json`
(SHA-256 `3557b87c25173714d4422a0d738831656e98430d25d923f8aa1b419957e86c98`)
and the 4,096-token model limit. Token counts are **formatted text only**, before
truncation; numeric time series, DNA and crystal-feature tokens are separate.

## Identified records

The [base inventory](omnimodal_text_over_4096.tsv) lists all 126,787 formatted
examples with text over 4,096 tokens in the original joint configuration.
`source`, `shard`, and `key` identify a staged record; for Tulu the key is its
zero-based row index within the parquet file. `record_id` is included where
available. Coverage, shard SHA-256 values, invalid/held-out counts and the
inventory checksum are in the [base summary](omnimodal_text_over_4096.summary.json).

| Source | Formatted training records scanned | Text over 4,096 |
|---|---:|---:|
| ALM Core structure descriptions (`describe/train`) | 1,955,857 | 107,206 |
| Tulu 3 | 929,159 valid training rows | 19,298 |
| SciTS QA | 28,515 | 0 |
| SciTS numerical (forecasting and imputation) | 15,847 | 283 |
| KEGG QA | 1,159 | 0 |
| ALM Edit, seven buckets | 5,889,815 cached or source-only records | 0 |
| DREAM expression | Fixed 7-token prompt | 0 |

Tulu applies its deterministic 1% train/eval split; 711 additional training
rows were invalid due to empty assistant content. ALM Edit was scanned before
target-validity and train/eval dedup filtering; one record was already excluded
by its crystal cache.

The later ALM Core mixture also enables GPT-Narratives and `arxiv`, `camel` and
`mascqa`. The [supplemental inventory](omnimodal_alm_core_text_over_4096.tsv)
found no additional text over 4,096 in 1,451,485 non-held-out, cached
GPT-Narratives records (both description and application targets examined),
1,796,411 arXiv, 39,500 CAMEL, and 519 MaScQA training records. Its
[summary](omnimodal_alm_core_text_over_4096.summary.json) identifies the 2,000
held-out narratives, eight cache exclusions, source hashes and coverage. Text
bucket counts are before rank-dependent deduplication. Numerical-property
targets are formatted from finite Python floats and a fixed set of short
property names, rather than raw source narratives. A conservative normalized
byte-length bound for every configured property name is checked in
`tests/test_omnimodal_length_audit.py`.

## Runtime policy and merged length

These are audit inventories, not a hardcoded blocklist. Tulu and ALM Core
check lengths dynamically and skip overlength formatted examples; ALM Edit
skips overlength text in the joint loader. A source record can still be used
for a different, shorter target, such as a numerical property.

For interleaved SciTS, the initialized time-series encoder supplies its
reservation. With the tested 249-token reservation, text must fit within
3,847 tokens; otherwise the example is skipped without prefix truncation.
The [SciTS exclusion manifest](omnimodal_scits_length_exclusions.json)
identifies 311 numerical-route samples: the 283 text-over-4,096 examples above,
plus 28 whose text fits 4,096 but whose merged sequence does not. Its shard
hashes identify the audited snapshot. All 311 were checked against the actual
loader. Other modality tokens can similarly cause a merged-only overflow;
this text-only inventory does not enumerate those cases.

The numerical shards were subsequently rebuilt to add validated history-layout
metadata. The original, hash-matching shards remain at
`/flare/ModCon/pemami/data/SciTS-task-split/numerical-unqualified-9285330`.
All sample text, numerical arrays and target masks were independently checked
byte-for-byte against the rebuilt shards. The new numerical manifest records
the old and new shard hashes. The scanner accepts these only when the manifest
matches the hash in the version-controlled
[layout qualification record](omnimodal_scits_layout_qualification.json).

## Reproduction

The scanners are [scan_omnimodal_text_lengths.py](../tools/scan_omnimodal_text_lengths.py)
and [scan_alm_core_text_lengths.py](../tools/scan_alm_core_text_lengths.py).
Run each with `--help` for required staged data roots and a **new** output
path. Both use the local tokenizer, record source checksums, and refuse to
overwrite an existing result. The base scanner verifies the SciTS exclusion
manifest against the actual forecasting shards. Bounded smoke scans use
`--limit-shards-per-source`; such summaries explicitly mark themselves
incomplete.
