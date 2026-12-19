"""Formatting primitives for ALM source records."""

import torch

from .chatml import encode_chatml


def format_alm_describe(record, crystal, tokenizer, *, max_crystal_atoms, max_merged_length):
    """Format one LLM4Mat structure-description example for interleaved SFT.

    The atom cap must match the model configuration. Oversized merged examples
    are rejected rather than silently truncating the answer or its end marker.
    """
    if not isinstance(record, dict):
        raise ValueError("ALM describe record must be a mapping")
    description = record.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("ALM describe requires a nonempty description")
    if any(token in description for token in ("<crystal_start>", "<crystal_end>")):
        raise ValueError("ALM descriptions cannot contain crystal markers")
    if (
        not isinstance(crystal, torch.Tensor)
        or crystal.ndim != 2
        or crystal.shape[1] != 256
        or not crystal.is_floating_point()
        or not len(crystal)
        or not torch.isfinite(crystal).all()
    ):
        raise ValueError("ALM describe requires finite per-atom features of shape (N, 256)")
    if type(max_crystal_atoms) is not int or max_crystal_atoms < 1:
        raise ValueError("max_crystal_atoms must be a positive integer")
    if type(max_merged_length) is not int or max_merged_length < 1:
        raise ValueError("max_merged_length must be a positive integer")
    markers = ("<crystal_start>", "<crystal_end>")
    for marker in markers:
        token_id = tokenizer.convert_tokens_to_ids(marker)
        if (
            token_id not in tokenizer.all_special_ids
            or tokenizer.convert_ids_to_tokens(token_id) != marker
            or tokenizer.encode(marker, add_special_tokens=False) != [token_id]
        ):
            raise ValueError(f"{marker} must be a single special token")
    sample = encode_chatml([
        {"role": "system", "content": "You are an expert at materials science and atomistic structure."},
        {"role": "user", "content": "".join(markers) + "\nDescribe the structure of this material."},
        {"role": "assistant", "content": description},
    ], tokenizer)
    merged_length = len(sample["text"]) - len(markers) + min(len(crystal), max_crystal_atoms)
    if merged_length > max_merged_length:
        raise ValueError(
            f"ALM describe merged length {merged_length} exceeds max_merged_length={max_merged_length}"
        )
    sample["crystal"] = crystal
    return sample
