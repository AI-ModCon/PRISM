"""Score PRISM ALM Bench generations using the released Table 3 protocol.

The task definitions follow ALM's eval_edit.py at commit
0f627bff14e3413c868c63018548bcb548a2f8a0. MatterSim is deliberately
loaded only by the scoring process, not by the PRISM training environment.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from applications.omnimodal.alm_bench_protocol import task_metadata
from ase import Atoms
from ase.io import read
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_atoms(struct):
    if not isinstance(struct, dict) or type(struct.get("cartesian")) is not bool:
        raise ValueError("Invalid input structure")
    elements = struct["elements"]
    coords = np.asarray(struct["coords"], dtype=float)
    cell = np.asarray(struct["lattice_mat"], dtype=float)
    if (
        not elements or cell.shape != (3, 3) or coords.shape != (len(elements), 3)
        or not np.isfinite(cell).all() or not np.isfinite(coords).all()
    ):
        raise ValueError("Invalid input lattice or coordinates")
    kwargs = {"positions" if struct["cartesian"] else "scaled_positions": coords}
    return Atoms(symbols=elements, cell=cell, pbc=True, **kwargs)


def _candidate_atoms(cif):
    if not isinstance(cif, str) or not cif.strip():
        return None, "empty CIF"
    try:
        atoms = read(io.BytesIO(cif.encode("utf-8")), format="cif")
    except (ValueError, KeyError, IndexError, AssertionError, UnicodeError) as exc:
        return None, f"invalid CIF: {exc}"
    if (
        not len(atoms) or atoms.cell.rank != 3
        or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all()
    ):
        return None, "nonfinite or empty structure"
    return atoms, None


def _relaxable(atoms):
    if not len(atoms) or atoms.cell.rank != 3:
        return False
    volume = float(atoms.get_volume())
    lengths = atoms.cell.lengths()
    return bool(
        math.isfinite(volume) and volume > 1e-3
        and 0.5 <= volume / len(atoms) <= 1e4
        and np.isfinite(lengths).all() and (lengths >= 0.5).all() and (lengths <= 500).all()
        and all(1 <= int(z) <= 94 for z in atoms.numbers)
    )


class MatterSimRelaxer:
    """Relax one structure per call with a shared explicit MatterSim potential."""

    def __init__(self, potential_path, device):
        from mattersim.applications.batch_relax import BatchRelaxer
        from mattersim.forcefield.potential import Potential

        self.potential = Potential.from_checkpoint(
            load_path=str(potential_path), device=device, load_training_state=False
        )
        self.relaxer_type = BatchRelaxer

    def __call__(self, atoms):
        if len(atoms) > 512:
            raise ValueError("MatterSim BatchRelaxer supports at most 512 atoms per structure")
        relaxer = self.relaxer_type(
            potential=self.potential, filter="EXPCELLFILTER", fmax=0.05, max_n_steps=500
        )
        trajectories = relaxer.relax([atoms])
        if set(trajectories) != {0} or not trajectories[0]:
            raise ValueError("MatterSim returned an incomplete relaxation trajectory")
        result = trajectories[0][-1]
        energy = float(result.info["total_energy"])
        if not math.isfinite(energy) or not _relaxable(result):
            raise ValueError("MatterSim returned nonfinite energy or invalid relaxed geometry")
        return result, energy / len(result)


def _valid(structure):
    distances = structure.distance_matrix + np.eye(len(structure)) * 1e6
    return bool(float(distances.min()) > 0.5)


def _doping(input_structure, structure, metadata, matcher):
    before = Counter(str(site.specie.symbol) for site in input_structure)
    after = Counter(str(site.specie.symbol) for site in structure)
    donor, dopant = metadata["donor"], metadata["dopant"]
    relabel = input_structure.copy()
    relabel.replace_species({donor: dopant})
    flags = {
        "dopant_present": after[dopant] > 0,
        "donor_removed": after[donor] == 0,
        "ratio_match": abs(after[dopant] / len(structure) - before[donor] / len(input_structure)) <= 0.10,
        "structurally_valid": _valid(structure),
        "distinct_from_relabel": not matcher.fit(structure, relabel),
    }
    return flags, all(flags.values())


def score_row(task, row, num_samples, relax):
    """Score one row; missing candidates remain in the denominator."""
    metadata = task_metadata(task, row)
    if metadata is None or metadata != row.get("task_metadata"):
        raise ValueError(f"Incorrect task metadata for {row.get('row_id')}")
    candidates = row.get("candidates")
    if row.get("status") not in ("generated", "cache_excluded", "composition_unavailable", "overlength"):
        raise ValueError(f"Unknown generation status: {row.get('status')}")
    if not isinstance(candidates, list) or len(candidates) > num_samples:
        raise ValueError("Invalid candidate list")
    if row.get("status") == "generated" and len(candidates) != num_samples:
        raise ValueError("Generated rows must contain exactly the requested candidate count")
    if row.get("status") != "generated" and candidates:
        raise ValueError("A failed row cannot contain generated candidates")
    matcher = StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10)
    try:
        input_atoms = _input_atoms(row["input_atoms_struct"])
        input_structure = AseAtomsAdaptor.get_structure(input_atoms)
    except (ValueError, KeyError, TypeError) as exc:
        return [{"success": False, "reason": f"invalid input structure: {exc}"}] * num_samples
    need_relax = task in ("atomtxt", "polymorph", "strain")
    relaxed_input = None
    input_energy = None
    if need_relax and candidates and _relaxable(input_atoms):
        relaxed_input, input_energy = relax(input_atoms)
    results = []
    for cif in candidates:
        atoms, reason = _candidate_atoms(cif)
        if atoms is None:
            results.append({"success": False, "reason": reason})
            continue
        try:
            structure = AseAtomsAdaptor.get_structure(atoms)
        except (ValueError, TypeError) as exc:
            results.append({"success": False, "reason": f"invalid structure: {exc}"})
            continue
        valid = _valid(structure)
        flags = {"structurally_valid": valid}
        success = False
        if task in ("doping", "strain"):
            flags, doping_correct = _doping(input_structure, structure, metadata, matcher)
            flags["doping_correct"] = doping_correct
            if task == "doping":
                success = doping_correct
            elif relaxed_input is not None and _relaxable(atoms):
                relaxed, _ = relax(atoms)
                initial_vpa = relaxed_input.get_volume() / len(relaxed_input)
                final_vpa = relaxed.get_volume() / len(relaxed)
                change = float(100 * (final_vpa / initial_vpa - 1))
                flags["realized_dv_pct"] = change
                flags["volume_match"] = abs(change - metadata["target_dv_pct"]) < 5.0
                success = doping_correct and flags["volume_match"]
        elif relaxed_input is not None and _relaxable(atoms):
            relaxed, energy = relax(atoms)
            comp_match = structure.composition.reduced_formula == input_structure.composition.reduced_formula
            flags["composition_preserved"] = comp_match
            if task == "polymorph":
                flags["structurally_distinct"] = not matcher.fit(input_structure, structure)
                flags["lower_energy"] = energy < input_energy
                success = flags["lower_energy"] and comp_match and flags["structurally_distinct"] and valid
            else:
                prop = metadata["property"]
                if prop == "formation_energy":
                    before, after = input_energy, energy
                elif prop == "density":
                    before = relaxed_input.get_masses().sum() * 1.66054 / relaxed_input.get_volume()
                    after = relaxed.get_masses().sum() * 1.66054 / relaxed.get_volume()
                else:
                    before = relaxed_input.get_volume() / len(relaxed_input)
                    after = relaxed.get_volume() / len(relaxed)
                delta = float(after - before)
                flags.update(property_input=float(before), property_generated=float(after), delta=delta)
                directed = delta > 0 if metadata["direction"] == "higher" else delta < 0
                if prop == "formation_energy":
                    success = directed
                else:
                    flags["distinct_from_input"] = not matcher.fit(structure, input_structure)
                    success = directed and valid and comp_match and flags["distinct_from_input"]
        if need_relax and (relaxed_input is None or not _relaxable(atoms)):
            flags["reason"] = "input or candidate cannot be relaxed"
        results.append({"success": bool(success), **flags})
    results.extend({"success": False, "reason": row.get("reason", row.get("status", "missing candidate"))}
                   for _ in range(num_samples - len(results)))
    return results


def score(task, rows, num_samples, relax):
    """Return failure-inclusive Table 3 cells and per-candidate evidence."""
    counts = {}
    scored = []
    for row in rows:
        metadata = row["task_metadata"]
        cell = f"{metadata['property']}_{metadata['direction']}" if task == "atomtxt" else task
        outcomes = score_row(task, row, num_samples, relax)
        counts.setdefault(cell, {"expected": 0, "success": 0})
        counts[cell]["expected"] += num_samples
        counts[cell]["success"] += sum(item["success"] for item in outcomes)
        scored.append({"row_id": row["row_id"], "cell": cell, "candidates": outcomes})
    for count in counts.values():
        count["rate"] = count["success"] / count["expected"]
    return counts, scored


def load_generations(path):
    with path.open(encoding="utf-8") as stream:
        lines = [json.loads(line) for line in stream]
    if len(lines) < 3 or lines[0].get("format") != "prism-alm-bench-generations-v1":
        raise ValueError("Invalid generation file header")
    header, footer = lines[0], lines[-1]
    rows = lines[1:-1]
    if (
        header.get("type") != "header" or footer.get("type") != "footer"
        or any(row.get("type") != "row" for row in rows)
        or len(rows) != header.get("selected_rows") or len(rows) != footer.get("rows")
        or type(header.get("num_samples")) is not int or header["num_samples"] < 1
        or header.get("task") not in ("atomtxt", "polymorph", "doping", "strain")
        or len({row.get("row_id") for row in rows}) != len(rows)
    ):
        raise ValueError("Incomplete or invalid generation file")
    return header, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--potential", type=Path, help="Local MatterSim 1M checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    inputs = [(path, *load_generations(path)) for path in args.generations]
    tasks = [header["task"] for _, header, _ in inputs]
    if len(set(tasks)) != len(tasks):
        parser.error("Provide at most one generation file for each task")
    relax = None
    if any(task != "doping" for task in tasks):
        if args.potential is None or not args.potential.is_file():
            parser.error("A local --potential is required for this task")
        relax = MatterSimRelaxer(args.potential, args.device)
    cells = {}
    scored = {}
    for _, header, rows in inputs:
        task = header["task"]
        task_cells, scored[task] = score(task, rows, header["num_samples"], relax)
        cells.update(task_cells)
    expected_cells = {
        f"{prop}_{direction}"
        for prop in ("formation_energy", "density", "volume")
        for direction in ("higher", "lower")
    } | {"polymorph", "doping", "strain"}
    result = {
        "format": "prism-alm-bench-table3-v1", "tasks": tasks,
        "generations": [{"path": str(path.resolve()), "sha256": _sha256(path), "header": header}
                        for path, header, _ in inputs],
        "potential_sha256": _sha256(args.potential) if args.potential else None,
        "device": args.device, "all_cells_present": expected_cells <= cells.keys(),
        "cells": cells, "records": scored,
        "reference": "learningmatter-mit/alm@0f627bff14e3413c868c63018548bcb548a2f8a0",
    }
    with args.output.open("x", encoding="utf-8") as writer:
        json.dump(result, writer, indent=2, allow_nan=False)
        writer.write("\n")


if __name__ == "__main__":
    main()
