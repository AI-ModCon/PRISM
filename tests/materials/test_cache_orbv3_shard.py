import io
import json
import tarfile

import numpy as np
import pytest
import torch

pytest.importorskip("ase")

from applications.material_science import cache_orbv3_shard as cache
from src.data.alm_cached_shard import iter_cached_shard


STRUCTURE = {
    "elements": ["Si", "O"],
    "coords": [[0, 0, 0], [0.25, 0.25, 0.25]],
    "lattice_mat": [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
    "cartesian": False,
}


class FixtureEncoder:
    device = "cpu"
    graph_device = "cpu"

    def encode(self, structures):
        return [
            np.repeat(np.asarray(atoms.numbers, dtype=np.float32)[:, None], 256, axis=1)
            for atoms in structures
        ]


def write_shard(path, rows):
    with tarfile.open(path, "w") as tar:
        for key, record in rows:
            data = json.dumps({"source": "fixture", "record": record}).encode()
            member = tarfile.TarInfo(key + ".json")
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))


def test_cache_preserves_keys_atom_order_and_provenance(tmp_path):
    source, output = tmp_path / "input.tar", tmp_path / "cache"
    other = {**STRUCTURE, "elements": ["C"], "coords": [[0, 0, 0]]}
    write_shard(source, [("000", {"atoms": STRUCTURE}), ("001", {"atoms": other})])
    checkpoint = "a" * 64
    cache.cache_shard(source, output, "atoms", FixtureEncoder(), 2, checkpoint)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["source_sha256"] == cache.sha256(source)
    assert manifest["features_sha256"] == cache.sha256(output / "features.tar")
    assert (manifest["samples"], manifest["atoms"], manifest["structure_field"]) == (2, 3, "atoms")
    with tarfile.open(output / "features.tar") as tar:
        assert tar.getnames() == ["000.npy", "001.npy"]
        first = np.load(io.BytesIO(tar.extractfile("000.npy").read()), allow_pickle=False)
        second = np.load(io.BytesIO(tar.extractfile("001.npy").read()), allow_pickle=False)
    assert first.shape == (2, 256) and first[:, 0].tolist() == [14, 8]
    assert second.shape == (1, 256) and second[0, 0] == 6
    paired = list(iter_cached_shard(source, output, structure_field="atoms", checkpoint_sha256=checkpoint))
    assert [row[0] for row in paired] == ["000", "001"]
    torch.testing.assert_close(paired[0][2], torch.from_numpy(first))
    with pytest.raises(FileExistsError):
        cache.cache_shard(source, output, "atoms", FixtureEncoder(), 2, "fixture")


def test_struct_and_cif_follow_ase_coordinate_conventions():
    from ase.io import write

    atoms = cache.structure_from_record({"atoms": STRUCTURE}, "atoms")
    np.testing.assert_allclose(atoms.positions[1], [1, 1, 1])
    cart = {**STRUCTURE, "cartesian": True}
    np.testing.assert_allclose(
        cache.structure_from_record({"input_atoms_struct": cart}, "input_atoms_struct").positions[1],
        [0.25, 0.25, 0.25],
    )
    text = io.BytesIO()
    write(text, atoms, format="cif")
    from_cif = cache.structure_from_record({"cif_structure": text.getvalue().decode()}, "cif_structure")
    assert from_cif.get_chemical_symbols() == atoms.get_chemical_symbols()
    np.testing.assert_allclose(from_cif.positions, atoms.positions)


@pytest.mark.parametrize("rows", [
    [("000", {"atoms_struct": STRUCTURE})],
    [("000", {"atoms": STRUCTURE}), ("000", {"atoms": STRUCTURE})],
    [("000", {"atoms": {**STRUCTURE, "cartesian": None}})],
])
def test_invalid_input_never_publishes_cache(tmp_path, rows):
    source, output = tmp_path / "input.tar", tmp_path / "cache"
    write_shard(source, rows)
    with pytest.raises(ValueError):
        cache.cache_shard(source, output, "atoms", FixtureEncoder(), 2, "fixture")
    assert not output.exists()
    assert (tmp_path / "cache.incomplete").exists()


def test_invalid_encoder_output_never_publishes_cache(tmp_path):
    class BadEncoder:
        device = "cpu"
        graph_device = "cpu"

        def encode(self, structures):
            return [np.full((len(structures[0]), 256), np.nan, dtype=np.float32)]

    source, output = tmp_path / "input.tar", tmp_path / "cache"
    write_shard(source, [("000", {"atoms": STRUCTURE})])
    with pytest.raises(ValueError, match="Invalid features"):
        cache.cache_shard(source, output, "atoms", BadEncoder(), 1, "fixture")
    assert not output.exists()


class CarbonFailsEncoder(FixtureEncoder):
    def encode(self, structures):
        if any("C" in atoms.get_chemical_symbols() for atoms in structures):
            raise cache.NonFiniteFeatures("fixture")
        return super().encode(structures)


def test_nonfinite_structures_are_excluded_only_when_requested(tmp_path):
    source, output = tmp_path / "input.tar", tmp_path / "cache"
    carbon = {**STRUCTURE, "elements": ["C", "O"]}
    write_shard(source, [("000", {"atoms": STRUCTURE}), ("001", {"atoms": carbon}), ("002", {"atoms": STRUCTURE})])
    with pytest.raises(cache.NonFiniteFeatures):
        cache.cache_shard(source, tmp_path / "strict", "atoms", CarbonFailsEncoder(), 2, "a" * 64)
    cache.cache_shard(source, output, "atoms", CarbonFailsEncoder(), 2, "a" * 64, exclude_nonfinite=True)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["excluded"] == [{"key": "001", "reason": "nonfinite_orb_features"}]
    assert (manifest["samples"], manifest["atoms"]) == (2, 4)
    rows = iter_cached_shard(source, output, structure_field="atoms", checkpoint_sha256="a" * 64)
    assert [row[0] for row in rows] == ["000", "002"]

    manifest["excluded"].append({"key": "999", "reason": "absent"})
    (output / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="absent from the source"):
        list(iter_cached_shard(source, output, structure_field="atoms", checkpoint_sha256="a" * 64))


def test_empty_cif_exclusion_is_explicit_and_reader_verifies_it(tmp_path):
    from ase.io import write

    cif = io.BytesIO()
    write(cif, cache.structure_from_record({"atoms": STRUCTURE}, "atoms"), format="cif")
    source, output = tmp_path / "input.tar", tmp_path / "cache"
    write_shard(source, [
        ("000", {"cif_structure": cif.getvalue().decode()}),
        ("001", {"cif_structure": ""}),
    ])
    with pytest.raises(ValueError, match="nonempty CIF"):
        cache.cache_shard(source, tmp_path / "strict", "cif_structure", FixtureEncoder(), 2, "a" * 64)
    cache.cache_shard(
        source, output, "cif_structure", FixtureEncoder(), 2, "a" * 64,
        exclude_empty_cif=True,
    )
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["excluded"] == [{"key": "001", "reason": "empty_cif_structure"}]
    assert [row[0] for row in iter_cached_shard(
        source, output, structure_field="cif_structure", checkpoint_sha256="a" * 64
    )] == ["000"]


@pytest.mark.parametrize("device,expected_load", [("cpu", "cpu"), ("xpu:0", "cpu")])
def test_encoder_initializes_xpu_through_cpu(monkeypatch, tmp_path, device, expected_load):
    pretrained = pytest.importorskip("orb_models.forcefield.pretrained")
    calls = []

    class Model:
        model = None

        def __init__(self):
            self.model = self

        def to(self, target):
            calls.append(("move", target))
            return self

        def eval(self):
            return self

    def load(**kwargs):
        calls.append(("load", kwargs["device"]))
        return Model()

    monkeypatch.setattr(pretrained, "orb_v3_direct_20_omat", load)
    monkeypatch.setattr(cache, "version", lambda _: cache.ORB_VERSION)
    monkeypatch.setattr(cache, "sha256", lambda _: cache.CHECKPOINT_SHA256)
    encoder = cache.OrbEncoder(tmp_path / "weights", device)
    assert calls == ([("load", expected_load)] + ([("move", device)] if device.startswith("xpu") else []))
    assert encoder.graph_device == expected_load
