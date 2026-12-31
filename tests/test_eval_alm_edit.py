import io
from types import SimpleNamespace

import numpy as np
import torch
from applications.omnimodal.eval_alm_edit import evaluate, input_composition, score_cif, summarize
from ase import Atoms
from ase.io import write


def _cif():
    buffer = io.BytesIO()
    write(buffer, Atoms(numbers=[79, 83, 15, 15], scaled_positions=np.eye(4, 3) * .3,
                        cell=np.eye(3) * 5, pbc=True), format="cif")
    return buffer.getvalue().decode()


def test_strict_composition_is_derived_only_from_unambiguous_prompt():
    record = {"user_prompt": "Build the structure of AuBiP2 where Au is at the vertex and 4 atoms are present",
              "atoms_struct": {"elements": ["H", "He"]}}
    assert input_composition(record) == [79, 83, 15, 15]
    record["atoms_struct"] = {"elements": ["O", "C", "C", "C"]}
    assert input_composition(record) == [79, 83, 15, 15]
    record["user_prompt"] = "Build the structure of AuBiP2 where Au is at the vertex and 5 atoms are present"
    assert input_composition(record) is None
    assert input_composition({"user_prompt": "Generate a conducting oxide"}) is None


def test_cif_scoring_checks_composition_and_invalid_output():
    result = score_cif(_cif(), [79, 83, 15, 15], [79, 83, 15, 15])
    assert result["status"] == "ok" and result["matches_conditioned_composition"]
    assert score_cif("", [1, 2], [1, 2])["status"] == "invalid_cif"


def test_strict_mode_never_uses_target_composition_to_condition(monkeypatch, tmp_path):
    import applications.omnimodal.eval_alm_edit as edit

    record = {"user_prompt": "Build the structure of AuBiP2 where Au is at the vertex and 4 atoms are present",
              "atoms_struct": {"elements": ["H", "He"], "lattice_mat": (np.eye(3) * 5).tolist(),
                               "coords": [[0, 0, 0], [.5, .5, .5]]}}
    monkeypatch.setattr(edit, "_iter_source_shard", lambda _: iter([("0", {"record": record}, None)]))
    monkeypatch.setattr(edit, "format_alm_edit_prompt", lambda *args, **kwargs: {"text": torch.tensor([1, 2])})

    class Model:
        backbone_tokenizer = object()
        config = SimpleNamespace(max_crystal_atoms=10, max_merged_seq_length=100)

        def eval(self):
            pass

        def predict(self, inputs, requested_outputs, decoder_kwargs):
            assert "crystal_target" not in inputs
            assert decoder_kwargs["crystal"]["atomic_numbers"] == [79, 83, 15, 15]
            return SimpleNamespace(predictions={"crystal": [_cif()]})

    rows, complete = evaluate(Model(), [(tmp_path / "source.tar", None)], protocol="strict_input",
                              checkpoint_sha256="0" * 64, device=torch.device("cpu"),
                              diffusion_steps=1, guidance_scale=1, num_samples=1, limit=None)
    assert complete and rows[0]["outputs"][0]["matches_conditioned_composition"]
    assert not rows[0]["outputs"][0]["matches_target_composition"]
    metrics = summarize(rows + [{"status": "composition_unavailable", "outputs": []}])
    assert metrics["record_generation_coverage"] == .5
    assert metrics["valid_geometry_outputs"] == 1
    assert metrics["target_composition_matches"] == 0
