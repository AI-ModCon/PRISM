import pytest
import torch

pytest.importorskip("ase")

from src.data.alm_tasks import prepare_alm_edit_target

CELL = [[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.0, 0.0, 6.0]]


def test_edit_target_converts_cartesian_and_wraps_fractional_coordinates():
    frac = torch.tensor([[0.25, 0.5, 0.75], [1.25, -0.25, 0.0]], dtype=torch.float64)
    cartesian = (frac @ torch.tensor(CELL, dtype=torch.float64)).tolist()
    expected = torch.tensor([[0.25, 0.5, 0.75], [0.25, 0.75, 0.0]])
    for coords, is_cartesian in ((cartesian, True), (frac.tolist(), False)):
        target = prepare_alm_edit_target({
            "elements": ["Fe ", "O"], "lattice_mat": CELL, "coords": coords, "cartesian": is_cartesian,
        })
        assert torch.allclose(target["frac"], expected, atol=1e-6)
        assert target["frac"].dtype == torch.float32 and target["cell"].dtype == torch.float32
        assert target["atomic_numbers"].tolist() == [26, 8]


@pytest.mark.parametrize("change", [
    {"elements": ["Fe"], "coords": [[0.0, 0.0, 0.0]]},
    {"elements": ["Fe", "Qq"]},
    {"lattice_mat": [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0]]},
    {"lattice_mat": [[-4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]]},
    {"lattice_mat": [[40.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]]},
    {"coords": [[0.0, 0.0, 0.0]]},
    {"coords": [[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]]},
    {"cartesian": "false"},
])
def test_edit_target_rejects_invalid_geometry(change):
    struct = {"elements": ["Fe", "O"], "lattice_mat": CELL,
              "coords": [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], "cartesian": False} | change
    with pytest.raises(ValueError):
        prepare_alm_edit_target(struct)
