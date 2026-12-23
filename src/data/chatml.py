"""Encode ChatML training conversations with assistant-only supervision."""

from collections.abc import Mapping, Sequence

import torch


def encode_chatml(messages: Sequence[Mapping[str, str]], tokenizer) -> dict[str, torch.Tensor]:
    """Return one unpadded ``text``/``text_labels`` training example.

    Assistant content and its end marker are supervised; all other tokens,
    including role headers and turn-separating newlines, are ignored. Encode
    headers and contents separately so a subword cannot cross their boundary.
    """
    markers = ("<|im_start|>", "<|im_end|>")
    added = getattr(tokenizer, "added_tokens_decoder", None)
    for marker in markers:
        token_id = tokenizer.convert_tokens_to_ids(marker)
        is_special = (
            token_id is not None
            and (
                token_id in getattr(tokenizer, "all_special_ids", ())
                or (
                    isinstance(added, dict)
                    and token_id in added
                    and bool(getattr(added[token_id], "special", False))
                )
            )
        )
        if (
            token_id is None
            or not is_special
            or tokenizer.convert_ids_to_tokens(token_id) != marker
            or tokenizer.encode(marker, add_special_tokens=False) != [token_id]
        ):
            raise ValueError(f"ChatML delimiter {marker!r} must be a single special token")
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
        raise ValueError("messages must be a nonempty sequence")

    ids: list[int] = []
    labels: list[int] = []
    assistant_seen = False

    def append(text: str, supervised: bool) -> None:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        ids.extend(tokens)
        labels.extend(tokens if supervised else [-100] * len(tokens))

    for message in messages:
        if not isinstance(message, Mapping):
            raise ValueError("Each message must be a mapping with role and content")
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError("Each message needs a supported role and string content")
        if any(marker in content for marker in markers):
            raise ValueError("Message content cannot contain ChatML delimiters")
        if role == "assistant" and not content:
            raise ValueError("Assistant content must not be empty")
        is_assistant = role == "assistant"
        assistant_seen |= is_assistant
        append(f"{markers[0]}{role}\n", False)
        append(content, is_assistant)
        append(markers[1], is_assistant)
        append("\n", False)
    if not assistant_seen:
        raise ValueError("Training conversations must contain an assistant message")
    return {
        "text": torch.tensor(ids, dtype=torch.long),
        "text_labels": torch.tensor(labels, dtype=torch.long),
    }
