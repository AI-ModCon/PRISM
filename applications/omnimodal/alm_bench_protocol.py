"""ALM Bench Table 3 task selection and input-derived compositions."""

from __future__ import annotations

import hashlib
import re
from collections import Counter

from ase.data import atomic_numbers

_DIRECTION = re.compile(
    r"-(formation_energy|density|band_gap|volume)-(higher|lower|larger|smaller)$"
)
_STRAIN = re.compile(r"dV_([+-]?[0-9.]+)pct")
_SUBSTITUTIONS = tuple(re.compile(pattern) for pattern in (
    r"replacing all ([A-Z][a-z]?) atoms with ([A-Z][a-z]?)",
    r"substitute ([A-Z][a-z]?) sites with ([A-Z][a-z]?)",
    r"Replace the ([A-Z][a-z]?) sublattice with ([A-Z][a-z]?)",
    r"Apply a ([A-Z][a-z]?)->\s*([A-Z][a-z]?) substitution",
    r"replacing all ([A-Z][a-z]?) sites with ([A-Z][a-z]?)",
))


def task_metadata(task, record):
    """Return the benchmark task metadata, or None for rows excluded upstream."""
    row_id, prompt = record.get("row_id"), record.get("user_prompt")
    if not isinstance(row_id, str) or not isinstance(prompt, str):
        raise ValueError("Benchmark records require string row_id and user_prompt")
    if task == "atomtxt":
        match = _DIRECTION.search(row_id)
        if match is None or match[1] == "band_gap":
            return None
        return {
            "property": match[1],
            "direction": "higher" if match[2] in ("higher", "larger") else "lower",
        }
    if task == "polymorph":
        return {}
    if task not in ("doping", "strain"):
        raise ValueError(f"Unknown benchmark task: {task}")
    substitution = next((match for regex in _SUBSTITUTIONS if (match := regex.search(prompt))), None)
    if substitution is None:
        return None
    metadata = {"donor": substitution[1], "dopant": substitution[2]}
    if task == "strain":
        match = _STRAIN.search(row_id)
        if match is None:
            return None
        metadata["target_dv_pct"] = float(match[1])
    return metadata


def select_rows(rows, task, *, seed, max_rows, rows_per_cell=None):
    """Select the same hash-ordered eligible row pool as the released evaluator."""
    if type(seed) is not int or type(max_rows) is not int or max_rows < 0:
        raise ValueError("seed must be an integer and max_rows must be nonnegative")
    if rows_per_cell is not None and (
        type(rows_per_cell) is not int or rows_per_cell < 1 or max_rows
    ):
        raise ValueError("rows_per_cell must be positive and cannot be combined with max_rows")
    selected = []
    seen = set()
    for shard, key, sample in rows:
        record = sample["record"]
        row_id = record.get("row_id")
        metadata = task_metadata(task, record)
        if metadata is None:
            continue
        if row_id in seen:
            raise ValueError(f"Duplicate benchmark row_id: {row_id}")
        seen.add(row_id)
        order = hashlib.md5(f"{row_id}:{seed}".encode(), usedforsecurity=False).digest()
        selected.append((order, row_id, shard, key, sample, metadata))
    selected.sort(key=lambda row: (row[0], row[1]))
    if rows_per_cell is not None:
        cells = (
            {f"{prop}_{direction}" for prop in ("formation_energy", "density", "volume")
             for direction in ("higher", "lower")}
            if task == "atomtxt" else {task}
        )
        counts = dict.fromkeys(cells, 0)
        subset = []
        for row in selected:
            metadata = row[-1]
            cell = f"{metadata['property']}_{metadata['direction']}" if task == "atomtxt" else task
            if counts[cell] < rows_per_cell:
                counts[cell] += 1
                subset.append(row)
        if any(count != rows_per_cell for count in counts.values()):
            raise ValueError(f"Not enough eligible rows per cell: {counts}")
        return subset
    return selected[:max_rows] if max_rows else selected


def conditioned_numbers(task, record, metadata):
    """Determine observed atomic numbers solely from input structure and instruction."""
    struct = record.get("input_atoms_struct")
    if not isinstance(struct, dict) or not isinstance(struct.get("elements"), list):
        raise ValueError("Benchmark row has no input structure elements")
    elements = struct["elements"]
    if not elements or any(not isinstance(e, str) or e not in atomic_numbers or e == "X" for e in elements):
        raise ValueError("Benchmark input contains unknown or missing elements")
    if task in ("doping", "strain"):
        donor, dopant = metadata["donor"], metadata["dopant"]
        if donor not in Counter(elements) or dopant not in atomic_numbers or dopant == "X":
            raise ValueError("Requested substitution is not applicable to the input structure")
        elements = [dopant if element == donor else element for element in elements]
    return [atomic_numbers[element] for element in elements]
