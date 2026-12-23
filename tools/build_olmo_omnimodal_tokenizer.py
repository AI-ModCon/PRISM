"""Extend the local OLMo interleaved tokenizer with crystal and ChatML tokens."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tokenizers/prism-olmo-1b-interleaved"
DESTINATION = ROOT / "tokenizers/prism-olmo-1b-omnimodal"
CRYSTAL_TOKENS = ["<crystal_start>", "<crystal_end>"] + [
    f"[atoms_{index}]" for index in range(8)
]
CHATML_TOKENS = ["<|im_start|>", "<|im_end|>"]
NEW_TOKENS = CRYSTAL_TOKENS + CHATML_TOKENS


def vocab_fingerprint(vocab: dict[str, int]) -> str:
    encoded = json.dumps(vocab, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    original_vocab = tokenizer.get_vocab()
    existing = set(original_vocab).intersection(NEW_TOKENS)
    if existing:
        raise ValueError(f"New tokens already exist in source vocabulary: {sorted(existing)}")
    if args.destination.exists():
        raise FileExistsError(f"Destination already exists: {args.destination}")

    added = tokenizer.add_special_tokens(
        {"additional_special_tokens": NEW_TOKENS},
        replace_additional_special_tokens=False,
    )
    if added != len(NEW_TOKENS):
        raise RuntimeError(f"Expected {len(NEW_TOKENS)} added tokens, got {added}")
    tokenizer.save_pretrained(args.destination)

    saved = AutoTokenizer.from_pretrained(args.destination, local_files_only=True)
    vocab = saved.get_vocab()
    if any(vocab.get(token) != token_id for token, token_id in original_vocab.items()):
        raise RuntimeError("An existing token ID changed during tokenizer creation")
    for token in NEW_TOKENS:
        if token not in saved.all_special_tokens or saved.encode(token, add_special_tokens=False) != [vocab[token]]:
            raise RuntimeError(f"New token did not round-trip as a special token: {token}")
    print(f"vocabulary size: {len(saved)}")
    print(f"vocabulary SHA-256: {vocab_fingerprint(vocab)}")
    for token in NEW_TOKENS:
        print(f"{token}: {vocab[token]}")


if __name__ == "__main__":
    main()
