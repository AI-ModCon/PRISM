"""Read paired ALM source records and cached OrbV3 features."""

import hashlib
import io
import json
import mmap
import tarfile
from pathlib import Path

import numpy as np
import torch


def _sha256(path):
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return hashlib.sha256(data).hexdigest()


def iter_cached_shard(source, cache_dir, *, structure_field, checkpoint_sha256):
    """Yield source records and per-atom tensors from a verified shard pair.

    The expected input field is mandatory so Edit targets cannot accidentally be
    used as input structures. Source and feature members must have matching
    ordered keys, and both files must match the completed cache manifest.
    Source records listed in the manifest's ``excluded`` entries have no
    features and are skipped; every listed key must occur in the source.
    """
    source, cache_dir = Path(source), Path(cache_dir)
    if structure_field not in ("atoms", "cif_structure", "input_atoms_struct"):
        raise ValueError(f"Unsupported input structure field: {structure_field}")
    if (
        not isinstance(checkpoint_sha256, str)
        or len(checkpoint_sha256) != 64
        or any(c not in "0123456789abcdef" for c in checkpoint_sha256)
    ):
        raise ValueError("Expected checkpoint SHA-256 must be lowercase hexadecimal")
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "alm-orbv3-node-features-v1"
        or manifest.get("complete") is not True
        or manifest.get("model") != "orb_v3_direct_20_omat"
        or manifest.get("checkpoint_sha256") != checkpoint_sha256
        or manifest.get("structure_field") != structure_field
        or manifest.get("feature_width") != 256
        or manifest.get("feature_dtype") != "float32"
        or type(manifest.get("samples")) is not int
        or manifest["samples"] < 1
        or type(manifest.get("atoms")) is not int
        or manifest["atoms"] < 1
    ):
        raise ValueError("Invalid or incompatible OrbV3 cache manifest")
    entries = manifest.get("excluded", [])
    if not isinstance(entries, list) or any(
        not isinstance(e, dict) or not isinstance(e.get("key"), str) or not e["key"].isdecimal()
        or not isinstance(e.get("reason"), str) for e in entries
    ):
        raise ValueError("Invalid excluded entries in OrbV3 cache manifest")
    excluded = {e["key"] for e in entries}
    if len(excluded) != len(entries):
        raise ValueError("Duplicate excluded keys in OrbV3 cache manifest")
    features_path = cache_dir / "features.tar"
    if _sha256(source) != manifest.get("source_sha256"):
        raise ValueError("ALM source shard hash mismatch")
    if _sha256(features_path) != manifest.get("features_sha256"):
        raise ValueError("OrbV3 feature shard hash mismatch")

    count = atoms_count = 0
    seen = set()
    skipped = set()
    with tarfile.open(source, "r") as source_tar, tarfile.open(features_path, "r") as feature_tar:
        features = iter(feature_tar)
        for source_member in source_tar:
            if not source_member.isfile() or not source_member.name.endswith(".json"):
                raise ValueError("Unexpected ALM source or feature shard member")
            key = source_member.name[:-5]
            if not key.isdecimal() or key in seen:
                raise ValueError("ALM source and feature keys differ or are duplicated")
            seen.add(key)
            if key in excluded:
                skipped.add(key)
                continue
            feature_member = next(features, None)
            if feature_member is None:
                raise ValueError("ALM source and feature shard lengths differ")
            if (
                not feature_member.isfile()
                or not feature_member.name.endswith(".npy")
                or feature_member.name != key + ".npy"
            ):
                raise ValueError("ALM source and feature keys differ or are duplicated")
            sample = json.load(source_tar.extractfile(source_member))
            if not isinstance(sample, dict) or not isinstance(sample.get("record"), dict):
                raise ValueError(f"Invalid ALM source sample {key}")
            record = sample["record"]
            if structure_field not in record or record[structure_field] is None:
                raise ValueError(f"Missing {structure_field} in source sample {key}")
            array = np.load(io.BytesIO(feature_tar.extractfile(feature_member).read()), allow_pickle=False)
            if (
                not isinstance(array, np.ndarray)
                or array.dtype != np.float32
                or array.ndim != 2
                or array.shape[1] != 256
                or not len(array)
                or not np.isfinite(array).all()
            ):
                raise ValueError(f"Invalid OrbV3 features for source sample {key}")
            if structure_field != "cif_structure":
                struct = record[structure_field]
                if not isinstance(struct, dict) or not isinstance(struct.get("elements"), list):
                    raise ValueError(f"Invalid {structure_field} in source sample {key}")
                if len(struct["elements"]) != len(array):
                    raise ValueError(f"Crystal atom count mismatch for source sample {key}")
            count += 1
            atoms_count += len(array)
            yield key, sample, torch.from_numpy(array)
        if next(features, None) is not None:
            raise ValueError("ALM source and feature shard lengths differ")
    if skipped != excluded:
        raise ValueError("OrbV3 cache excludes keys absent from the source shard")
    if count != manifest["samples"] or atoms_count != manifest["atoms"]:
        raise ValueError("ALM cache manifest counts do not match shard contents")
