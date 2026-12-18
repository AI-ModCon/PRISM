# OLMo 1B omnimodal tokenizer

Generated from `../prism-olmo-1b-interleaved` using
`python tools/build_olmo_omnimodal_tokenizer.py`. All original token IDs and
special-token designations are preserved.

| Tokens | IDs |
| --- | --- |
| `<crystal_start>`, `<crystal_end>` | 50296, 50297 |
| `[atoms_0]` through `[atoms_7]` | 50298 through 50305 |
| `<\|im_start\|>`, `<\|im_end\|>` | 50306, 50307 |

Vocabulary size: 50308. Vocabulary SHA-256:
`5cda663263a6ce1a07828ca34633b33b972722ffe3739336b0dbad4f1aaf270d`.
The hash covers the UTF-8 JSON serialization of the complete token-to-ID
mapping, sorted by token, without whitespace and without ASCII escaping.
It does not fingerprint tokenizer configuration or normalization.

Asset SHA-256 hashes (generated with Transformers 4.57.6):

- `tokenizer.json`: `3557b87c25173714d4422a0d738831656e98430d25d923f8aa1b419957e86c98`
- `tokenizer_config.json`: `a26f0440a3ceccb4b52543d5bf49c743f7cfa56129cb7dbada52cd7559f1cb79`
- `special_tokens_map.json`: `185bca266ad2ac8d6353782004bee2270066cb789a328e63034281c4d58e4fc7`
