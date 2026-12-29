"""Formatting primitives for ALM source records."""

import json
import math

import numpy as np
import torch

from .chatml import encode_chatml


class ALMEditSequenceTooLong(ValueError):
    def __init__(self, text_length, merged_length, limit):
        self.text_length = text_length
        super().__init__(f"ALM Edit merged length {merged_length} exceeds max_merged_length={limit}")


def format_alm_camel(record, tokenizer, *, max_length):
    """Format one staged CAMEL question-answer record."""
    if not isinstance(record, dict):
        raise ValueError("ALM CAMEL record must be a mapping")
    question, answer = record.get("message_1"), record.get("message_2")
    if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
        raise ValueError("ALM CAMEL requires a nonempty question and answer")
    topics = (record.get("topic;"), record.get("topic"), record.get("sub_topic"))
    if any(value is not None and not isinstance(value, str) for value in topics):
        raise ValueError("ALM CAMEL topic fields must be strings")
    topic = topics[0] or topics[1] or ""
    sub_topic = topics[2] or ""
    system = "You are a helpful science assistant."
    if topic or sub_topic:
        system += f" (Topic: {topic} / {sub_topic})"
    return _format_text_chat(system, question, answer, tokenizer, max_length=max_length)


def format_alm_arxiv(record, tokenizer, *, max_length):
    """Format one staged JARVIS arXiv title-to-abstract record."""
    if not isinstance(record, dict):
        raise ValueError("ALM arXiv record must be a mapping")
    title, categories, abstract = record.get("title"), record.get("categories"), record.get("abstract")
    if not isinstance(abstract, str) or not abstract.strip():
        raise ValueError("ALM arXiv requires a nonempty abstract")
    if (title is not None and not isinstance(title, str)) or (
        categories is not None and not isinstance(categories, str)
    ):
        raise ValueError("ALM arXiv title and categories must be strings or null")
    return _format_text_chat(
        "You are a scientific writing assistant. Given a paper title and arXiv categories, write a plausible abstract.",
        f"Title: {title or ''}\nCategories: {categories or ''}\n\nAbstract:",
        abstract, tokenizer, max_length=max_length,
    )


def format_alm_mascqa(record, tokenizer, *, max_length):
    """Format one staged MaScQA question and answer."""
    if not isinstance(record, dict):
        raise ValueError("ALM MaScQA record must be a mapping")
    question, answer = record.get("question"), record.get("answer")
    if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
        raise ValueError("ALM MaScQA requires a nonempty question and answer")
    return _format_text_chat(
        "You are a materials science expert. Answer the question concisely.",
        question, answer, tokenizer, max_length=max_length,
    )


def _format_text_chat(system, question, answer, tokenizer, *, max_length):
    if type(max_length) is not int or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if any(marker in content for content in (system, question, answer)
           for marker in ("<crystal_start>", "<crystal_end>")):
        raise ValueError("ALM text examples cannot contain crystal markers")
    sample = encode_chatml([
        {"role": "system", "content": system},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ], tokenizer)
    if len(sample["text"]) > max_length:
        raise ValueError(f"ALM text length {len(sample['text'])} exceeds max_length={max_length}")
    return sample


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
    """Format one explicitly selected numeric crystal property task.

    The caller must select a property appropriate for the source dataset.
    """
    if not isinstance(record, dict):
        raise ValueError("ALM property record must be a mapping")
    if (
        not isinstance(property_name, str)
        or not property_name.strip()
        or property_name != property_name.strip()
        or not property_name.isprintable()
        or any(marker in property_name for marker in ("<crystal_start>", "<crystal_end>", "<|im_start|>", "<|im_end|>"))
    ):
        raise ValueError("ALM property name must be a nonempty safe string")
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


def format_alm_narrative(record, crystal, tokenizer, *, task, max_crystal_atoms, max_merged_length):
    """Format a GPT-Narratives description or applications example."""
    if not isinstance(record, dict):
        raise ValueError("ALM narrative record must be a mapping")
    if task == "describe":
        field = "gpt_text"
        system = "You are an expert at materials science and atomistic structure."
        question = "Provide a detailed narrative description of this material and its properties."
    elif task == "applications":
        field = "gpt_explanation"
        system = "You are a material scientist reasoning about applications and use cases."
        question = "Based on this material's properties, list plausible application areas with reasoning."
    else:
        raise ValueError("ALM narrative task must be 'describe' or 'applications'")
    answer = record.get(field)
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"ALM narrative requires a nonempty {field}")
    return _format_crystal_chat(
        system, question, answer, crystal, tokenizer,
        max_crystal_atoms=max_crystal_atoms, max_merged_length=max_merged_length,
    )


def _validate_crystal(crystal):
    if (
        not isinstance(crystal, torch.Tensor)
        or crystal.ndim != 2
        or crystal.shape[1] != 256
        or not crystal.is_floating_point()
        or not len(crystal)
        or not torch.isfinite(crystal).all()
    ):
        raise ValueError("ALM requires finite per-atom features of shape (N, 256)")


def _validate_limits(max_crystal_atoms, max_merged_length):
    if type(max_crystal_atoms) is not int or max_crystal_atoms < 1:
        raise ValueError("max_crystal_atoms must be a positive integer")
    if type(max_merged_length) is not int or max_merged_length < 1:
        raise ValueError("max_merged_length must be a positive integer")


def _is_special_token(tokenizer, token_id: int) -> bool:
    if token_id in getattr(tokenizer, "all_special_ids", ()):
        return True
    added = getattr(tokenizer, "added_tokens_decoder", None)
    return isinstance(added, dict) and token_id in added and bool(getattr(added[token_id], "special", False))


def _validate_special_tokens(tokenizer, markers):
    for marker in markers:
        token_id = tokenizer.convert_tokens_to_ids(marker)
        if (
            token_id is None
            or not _is_special_token(tokenizer, token_id)
            or tokenizer.convert_ids_to_tokens(token_id) != marker
            or tokenizer.encode(marker, add_special_tokens=False) != [token_id]
        ):
            raise ValueError(f"{marker} must be a single special token")


def _format_crystal_chat(system, question, answer, crystal, tokenizer, *, max_crystal_atoms, max_merged_length):
    markers = ("<crystal_start>", "<crystal_end>")
    if any(token in answer for token in markers):
        raise ValueError("ALM answers cannot contain crystal markers")
    _validate_crystal(crystal)
    _validate_limits(max_crystal_atoms, max_merged_length)
    _validate_special_tokens(tokenizer, markers)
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


def format_alm_edit_prompt(record, tokenizer, *, max_crystal_atoms, max_merged_length, crystal=None):
    """Format a staged Edit prompt for structured decoding, without its target.

    ``crystal`` must be cached features of ``input_atoms_struct``, never the
    target structure. Diffusion targets and any auxiliary text loss are separate.
    """
    if not isinstance(record, dict):
        raise ValueError("ALM Edit record must be a mapping")
    user, anchor = record.get("user_prompt"), record.get("assistant_anchor")
    if not isinstance(user, str) or not user.strip() or not isinstance(anchor, str):
        raise ValueError("ALM Edit requires a nonempty user prompt and a string assistant anchor")
    markers = ("<crystal_start>", "<crystal_end>")
    atom_tokens = tuple(f"[atoms_{i}]" for i in range(8))
    if any(token in content for token in markers + atom_tokens for content in (user, anchor)):
        raise ValueError("ALM Edit prompt or anchor contains reserved tokens")
    has_input = record.get("input_atoms_struct") is not None
    if user.count("<atoms>") != int(has_input) or "<atoms>" in anchor:
        raise ValueError("ALM Edit input structure and <atoms> marker must occur together exactly once")
    if has_input != (crystal is not None):
        raise ValueError("ALM Edit input structures require cached input crystal features")
    _validate_limits(max_crystal_atoms, max_merged_length)
    _validate_special_tokens(tokenizer, atom_tokens)
    if has_input:
        _validate_crystal(crystal)
        struct = record["input_atoms_struct"]
        if (
            not isinstance(struct, dict)
            or not isinstance(struct.get("elements"), list)
            or len(struct["elements"]) != len(crystal)
        ):
            raise ValueError("ALM Edit input structure and feature atom counts must match")
        _validate_special_tokens(tokenizer, markers)
        user = user.replace("<atoms>", "".join(markers))
    sample = encode_chatml([
        {
            "role": "system",
            "content": "You are an expert materials scientist. When asked to generate a crystal "
                       "structure, provide a detailed description and conclude with the structure "
                       "generation tokens.",
        },
        {"role": "user", "content": user},
        {"role": "assistant", "content": anchor + "".join(atom_tokens)},
    ], tokenizer)
    merged_length = len(sample["text"])
    if has_input:
        merged_length += min(len(crystal), max_crystal_atoms) - len(markers)
    if merged_length > max_merged_length:
        raise ALMEditSequenceTooLong(len(sample["text"]), merged_length, max_merged_length)
    result = {"text": sample["text"]}
    if has_input:
        result["crystal"] = crystal
    return result


def prepare_alm_edit_target(struct):
    """Convert an Edit target ``atoms_struct`` into MatterGen-style tensors.

    Applies ALM's Stage 3 geometry filter: more than one atom, a finite lattice
    with determinant at least 1e-3, at most 100 A^3 per atom, and finite
    coordinates. Invalid targets raise instead of being silently dropped.
    """
    from ase.data import atomic_numbers

    if not isinstance(struct, dict):
        raise ValueError("ALM Edit target structure must be a mapping")
    elements = struct.get("elements")
    if not isinstance(elements, list) or len(elements) <= 1:
        raise ValueError("ALM Edit target must contain more than one atom")
    symbols = [e.strip() if isinstance(e, str) else e for e in elements]
    if any(not isinstance(s, str) or s not in atomic_numbers or s == "X" for s in symbols):
        raise ValueError("ALM Edit target contains an unknown element")
    try:
        cell = np.asarray(struct.get("lattice_mat"), dtype=np.float64)
        coords = np.asarray(struct.get("coords"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("ALM Edit target lattice and coordinates must be numeric") from exc
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("ALM Edit target lattice must be a finite 3x3 matrix")
    if coords.shape != (len(symbols), 3) or not np.isfinite(coords).all():
        raise ValueError("ALM Edit target coordinates must be finite with shape (N, 3)")
    volume = float(np.linalg.det(cell))
    if volume < 1e-3 or volume / len(symbols) > 100.0:
        raise ValueError("ALM Edit target lattice volume is outside the accepted range")
    cartesian = struct.get("cartesian", False)
    if not isinstance(cartesian, bool):
        raise ValueError("ALM Edit target cartesian flag must be a boolean")
    frac = np.linalg.solve(cell.T, coords.T).T if cartesian else coords
    frac = np.mod(frac, 1.0).astype(np.float32)
    # Values just below 1 can round to exactly 1 in float32.
    frac[frac >= 1.0] = 0.0
    return {
        "frac": torch.from_numpy(frac),
        "cell": torch.from_numpy(cell.astype(np.float32)),
        "atomic_numbers": torch.tensor([atomic_numbers[s] for s in symbols], dtype=torch.long),
    }
