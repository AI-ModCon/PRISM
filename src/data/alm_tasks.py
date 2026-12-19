"""Formatting primitives for ALM source records."""

import json
import math
import re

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
    return _format_crystal_chat(
        "You are an expert at materials science and atomistic structure.",
        "Describe the structure of this material.",
        description, crystal, tokenizer,
        max_crystal_atoms=max_crystal_atoms, max_merged_length=max_merged_length,
    )


def format_alm_property(record, property_name, crystal, tokenizer, *, max_crystal_atoms, max_merged_length):
    """Format one explicitly selected numeric LLM4Mat property task.

    The caller must select a property appropriate for the source dataset.
    """
    if not isinstance(record, dict):
        raise ValueError("ALM property record must be a mapping")
    if not isinstance(property_name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", property_name):
        raise ValueError("ALM property name must be an identifier")
    value = record.get(property_name)
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"ALM property {property_name!r} must be a finite number")
    try:
        numeric_value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"ALM property {property_name!r} must be a finite number") from exc
    if not math.isfinite(numeric_value):
        raise ValueError(f"ALM property {property_name!r} must be a finite number")
    return _format_crystal_chat(
        "You are a material scientist. Look at the atomistic structure of the given crystalline "
        'material and predict its property. The output must be in JSON format, e.g. '
        '{"property_name": predicted_value}. Answer as precisely and concisely as possible.',
        f"Property name: {property_name}.",
        json.dumps({property_name: numeric_value}, allow_nan=False),
        crystal, tokenizer,
        max_crystal_atoms=max_crystal_atoms, max_merged_length=max_merged_length,
    )


def _format_crystal_chat(system, question, answer, crystal, tokenizer, *, max_crystal_atoms, max_merged_length):
    markers = ("<crystal_start>", "<crystal_end>")
    if any(token in answer for token in markers):
        raise ValueError("ALM answers cannot contain crystal markers")
    if (
        not isinstance(crystal, torch.Tensor)
        or crystal.ndim != 2
        or crystal.shape[1] != 256
        or not crystal.is_floating_point()
        or not len(crystal)
        or not torch.isfinite(crystal).all()
    ):
        raise ValueError("ALM requires finite per-atom features of shape (N, 256)")
    if type(max_crystal_atoms) is not int or max_crystal_atoms < 1:
        raise ValueError("max_crystal_atoms must be a positive integer")
    if type(max_merged_length) is not int or max_merged_length < 1:
        raise ValueError("max_merged_length must be a positive integer")
    for marker in markers:
        token_id = tokenizer.convert_tokens_to_ids(marker)
        if (
            token_id not in tokenizer.all_special_ids
            or tokenizer.convert_ids_to_tokens(token_id) != marker
            or tokenizer.encode(marker, add_special_tokens=False) != [token_id]
        ):
            raise ValueError(f"{marker} must be a single special token")
    sample = encode_chatml([
        {"role": "system", "content": system},
        {"role": "user", "content": "".join(markers) + "\n" + question},
        {"role": "assistant", "content": answer},
    ], tokenizer)
    merged_length = len(sample["text"]) - len(markers) + min(len(crystal), max_crystal_atoms)
    if merged_length > max_merged_length:
        raise ValueError(
            f"ALM merged length {merged_length} exceeds max_merged_length={max_merged_length}"
        )
    sample["crystal"] = crystal
    return sample
