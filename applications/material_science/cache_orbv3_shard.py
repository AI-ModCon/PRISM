#!/usr/bin/env python3
"""Cache OrbV3 features for one ALM source-record shard."""

import argparse
import hashlib
import io
import json
import tarfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch


MODEL = "orb_v3_direct_20_omat"
ORB_VERSION = "0.5.5"
CHECKPOINT_SHA256 = "5b8dcf334f0bd47a9a84b62f07cee1f819e2293cb665fe423213b23b5f9c3c49"


class NonFiniteFeatures(ValueError):
    """Orb produced non-finite features, e.g. for overlapping atoms."""


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def structure_from_record(record, field):
    """Use the same ASE representations as ALM's offline cache builder."""
    from ase import Atoms
    from ase.io import read

    value = record[field]
    if field == "cif_structure":
        if not isinstance(value, str) or not value.strip():
            raise ValueError("cif_structure must be a nonempty CIF string")
        atoms = read(io.StringIO(value), format="cif")
    elif field in ("atoms", "input_atoms_struct"):
        if not isinstance(value, dict) or type(value.get("cartesian")) is not bool:
            raise ValueError(f"{field} must have a boolean cartesian field")
        position_key = "positions" if value["cartesian"] else "scaled_positions"
        atoms = Atoms(
            symbols=[s.strip() for s in value["elements"]],
            cell=value["lattice_mat"], pbc=True, **{position_key: value["coords"]},
        )
    else:
        raise ValueError(f"Unsupported input structure field: {field}")
    if not len(atoms) or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError(f"{field} contains an empty or non-finite structure")
    return atoms


class OrbEncoder:
    def __init__(self, checkpoint, device):
        from orb_models.forcefield import pretrained

        if version("orb-models") != ORB_VERSION:
            raise ValueError(f"Expected orb-models=={ORB_VERSION}")
        if sha256(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError("OrbV3 checkpoint SHA-256 does not match the pinned checkpoint")
        self.device = str(torch.device(device))
        is_xpu = torch.device(self.device).type == "xpu"
        self.graph_device = "cpu" if is_xpu else self.device
        self.model = pretrained.orb_v3_direct_20_omat(
            weights_path=str(checkpoint), device=self.graph_device, precision="float32-high",
            compile=False,
        )
        if is_xpu:
            self.model = self.model.to(self.device)
        self.model.model.eval()

    @torch.no_grad()
    def encode(self, structures):
        from orb_models.forcefield import atomic_system
        from orb_models.forcefield.base import batch_graphs

        graph = batch_graphs([
            atomic_system.ase_atoms_to_atom_graphs(
                atoms, self.model.system_config, device=self.graph_device,
            )
            for atoms in structures
        ])
        if self.graph_device != self.device:
            graph = graph.to(self.device)
        lengths = graph.n_node.cpu().tolist()
        if lengths != [len(atoms) for atoms in structures]:
            raise ValueError("Orb graph atom counts differ from the input structures")
        features = self.model.model(graph)["node_features"].detach().to("cpu")
        if features.shape != (sum(lengths), 256):
            raise ValueError("Orb returned invalid node features")
        if not torch.isfinite(features).all():
            raise NonFiniteFeatures("Orb returned non-finite node features")
        return [part.numpy().astype(np.float32, copy=False) for part in features.split(lengths)]


def cache_shard(
    source, destination, field, encoder, batch_size, checkpoint_hash, *,
    exclude_nonfinite=False, exclude_empty_cif=False,
):
    """Write keyed .npy features and a manifest, publishing only a complete cache.

    With ``exclude_nonfinite``, structures whose features are non-finite are
    omitted and listed in the manifest's ``excluded`` entries; otherwise the
    whole shard fails. ``exclude_empty_cif`` separately permits empty CIF
    strings to be recorded as exclusions.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if exclude_empty_cif and field != "cif_structure":
        raise ValueError("exclude_empty_cif requires the cif_structure field")
    source = Path(source)
    destination = Path(destination)
    incomplete = destination.with_name(destination.name + ".incomplete")
    if destination.exists() or incomplete.exists():
        raise FileExistsError(f"Output or incomplete output already exists: {destination}")
    source_hash = sha256(source)
    incomplete.mkdir(parents=True)
    names = set()
    atoms_count = 0
    pending = []
    excluded = []

    with tarfile.open(source, "r") as input_tar, tarfile.open(incomplete / "features.tar", "w") as output_tar:
        def flush():
            nonlocal atoms_count
            if not pending:
                return
            try:
                features = encoder.encode([atoms for _, atoms in pending])
            except NonFiniteFeatures:
                if not exclude_nonfinite:
                    raise
                features = []
                for key, atoms in pending:
                    try:
                        features.extend(encoder.encode([atoms]))
                    except NonFiniteFeatures:
                        features.append(None)
                        excluded.append({"key": key, "reason": "nonfinite_orb_features"})
            if len(features) != len(pending):
                raise ValueError("Encoder returned the wrong number of structures")
            for (key, atoms), array in zip(pending, features):
                if array is None:
                    continue
                array = np.asarray(array)
                if array.shape != (len(atoms), 256) or array.dtype != np.float32 or not np.isfinite(array).all():
                    raise ValueError(f"Invalid features for {key}")
                buffer = io.BytesIO()
                np.save(buffer, array, allow_pickle=False)
                content = buffer.getvalue()
                info = tarfile.TarInfo(key + ".npy")
                info.size = len(content)
                output_tar.addfile(info, io.BytesIO(content))
                atoms_count += len(atoms)
            pending.clear()

        for member in input_tar:
            if not member.isfile() or not member.name.endswith(".json"):
                raise ValueError(f"Unexpected source shard member: {member.name}")
            key = member.name[:-5]
            if not key.isdecimal() or key in names:
                raise ValueError(f"Invalid or duplicate source key: {member.name}")
            names.add(key)
            sample = json.load(input_tar.extractfile(member))
            if (
                exclude_empty_cif and isinstance(sample.get("record"), dict)
                and isinstance(sample["record"].get(field), str)
                and not sample["record"][field].strip()
            ):
                excluded.append({"key": key, "reason": "empty_cif_structure"})
                continue
            try:
                atoms = structure_from_record(sample["record"], field)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {field} in source sample {member.name}: {exc}") from exc
            pending.append((key, atoms))
            if len(pending) == batch_size:
                flush()
        flush()
    if not names:
        raise ValueError("Source shard is empty")
    if sha256(source) != source_hash:
        raise ValueError("Source shard changed while creating the cache")
    manifest = {
        "format": "alm-orbv3-node-features-v1",
        "complete": True,
        "source_shard": source.name,
        "source_sha256": source_hash,
        "structure_field": field,
        "model": MODEL,
        "orb_models_version": ORB_VERSION,
        "checkpoint_sha256": checkpoint_hash,
        "ase_version": version("ase"),
        "torch_version": str(torch.__version__),
        "device": encoder.device,
        "graph_device": encoder.graph_device,
        "batch_size": batch_size,
        "precision": "float32-high",
        "compiled": False,
        "feature_dtype": "float32",
        "feature_width": 256,
        "samples": len(names) - len(excluded),
        "excluded": excluded,
        "atoms": atoms_count,
        "features_sha256": sha256(incomplete / "features.tar"),
    }
    with (incomplete / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    incomplete.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="One ALM source-record tar shard")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--field", required=True, choices=("cif_structure", "atoms", "input_atoms_struct"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--exclude-nonfinite", action="store_true",
        help="Omit structures with non-finite features and list them in the manifest",
    )
    parser.add_argument(
        "--exclude-empty-cif", action="store_true",
        help="Omit empty CIF strings and list them in the manifest",
    )
    args = parser.parse_args()
    encoder = OrbEncoder(args.checkpoint, args.device)
    cache_shard(
        args.source, args.output, args.field, encoder, args.batch_size, CHECKPOINT_SHA256,
        exclude_nonfinite=args.exclude_nonfinite, exclude_empty_cif=args.exclude_empty_cif,
    )


if __name__ == "__main__":
    main()
