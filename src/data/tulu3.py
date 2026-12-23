"""Assistant-only SFT formatting and deterministic splitting for Tulu 3."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import torch

_RESERVED_MARKERS = ("<crystal_start>", "<crystal_end>")


def encode_tulu3_sft(
    record: Mapping,
    tokenizer,
    *,
    max_length: int,
) -> dict[str, torch.Tensor]:
    """Encode one Tulu 3 ``messages`` record with assistant-only SFT labels.

    Uses Tulu / OLMo native turn headers (``<|system|>``, ``<|user|>``,
    ``<|assistant|>``) and the tokenizer's EOS token (``<|endoftext|>``) rather
    than ChatML. Headers, system turns, and user turns are masked with ``-100``;
    only assistant content and its EOS token are supervised. Returns a pure-text
    ``{"text", "text_labels"}`` example compatible with ``MultimodalCollator``
    and ``UnifiedTransformer(..., task_id="text_lm")``.
    """
    if type(max_length) is not int or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if not isinstance(record, Mapping):
        raise ValueError("Tulu 3 record must be a mapping")
    messages = record.get("messages")
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
        raise ValueError("Tulu 3 record requires a nonempty 'messages' sequence")
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if type(eos_id) is not int or eos_id < 0:
        raise ValueError("Tokenizer must define a nonnegative integer eos_token_id")

    ids: list[int] = []
    labels: list[int] = []
    assistant_seen = False

    def append_text(text: str, supervised: bool) -> None:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        ids.extend(tokens)
        labels.extend(tokens if supervised else [-100] * len(tokens))

    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError("Each Tulu 3 message must be a mapping with role and content")
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError("Each Tulu 3 message needs a supported role and string content")
        if any(marker in content for marker in _RESERVED_MARKERS):
            raise ValueError("Tulu 3 message content cannot contain crystal markers")
        if role == "assistant":
            if not content.strip():
                raise ValueError("Assistant message content must not be empty")
            assistant_seen = True
            append_text("<|assistant|>\n", False)
            append_text(content, True)
            ids.append(eos_id)
            labels.append(eos_id)
            if index + 1 < len(messages):
                append_text("\n", False)
        else:
            append_text(f"<|{role}|>\n", False)
            append_text(content + "\n", False)

    if not assistant_seen:
        raise ValueError("Tulu 3 SFT example must contain at least one assistant message")
    if len(ids) > max_length:
        raise ValueError(f"Tulu 3 example length {len(ids)} exceeds max_length={max_length}")
    return {
        "text": torch.tensor(ids, dtype=torch.long),
        "text_labels": torch.tensor(labels, dtype=torch.long),
    }


def assign_tulu3_split(record: Mapping, *, eval_fraction: float = 0.01) -> str:
    """Deterministically assign a Tulu 3 record to ``'eval'`` or ``'train'``.

    Hashes ``record['id']`` when present (falling back to message content) so
    the split is reproducible across runs and has zero train/eval overlap.
    """
    if not (0.0 < eval_fraction < 1.0):
        raise ValueError(f"eval_fraction must be in (0, 1), got {eval_fraction!r}")
    key = record.get("id")
    if not isinstance(key, str) or not key.strip():
        messages = record.get("messages") or []
        key = "\0".join(
            f"{m.get('role','')}:{m.get('content','')}"
            for m in messages
            if isinstance(m, Mapping)
        )
    digest = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")
    bucket = digest / float(1 << 64)
    return "eval" if bucket < eval_fraction else "train"
