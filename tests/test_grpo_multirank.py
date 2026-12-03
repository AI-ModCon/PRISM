"""Multi-rank GRPO helpers, run on 2 CPU processes over gloo.

Averaging per-rank gradients (each rank's loss already divided by its own prompt
count) must equal one process stepping on both ranks' prompts; the LoRA init is
taken from rank 0; and the logging window merges every rank's rollouts. Skipped
where torchtune is not installed (trainer_grpo imports its GRPO loss).
"""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("torchtune")
from src.training.trainer_grpo import _average_gradients, _broadcast_params, _gather_window

pytestmark = pytest.mark.unit

WORLD = 2


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _prompts(rank: int) -> torch.Tensor:
    # Two prompts per rank, different on each rank.
    g = torch.Generator().manual_seed(100 + rank)
    return torch.randn(2, 4, generator=g)


def _loss(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # Mean over this rank's prompts, as ZoneDTrainer divides by num_prompts.
    return ((x @ w) ** 2).mean()


def _worker(rank: int, port: int, out: dict) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        torch.manual_seed(rank)  # different "LoRA init" per rank before the broadcast
        w = torch.nn.Parameter(torch.randn(4))
        unused = torch.nn.Parameter(torch.ones(3))  # no grad on any rank
        _broadcast_params([w, unused])
        _loss(w, _prompts(rank)).backward()
        _average_gradients([w, unused], WORLD)
        window = _gather_window(
            {
                "losses": [0.5 + rank],
                "rewards": {"correctness": [float(rank)] * 2},
                "timing": {"generate": 10.0 + rank},
                "comp_lens": [100 + rank],
                "zero_adv": rank,
                "groups": 2,
            },
            WORLD,
        )
        out[rank] = {"w": w.detach().clone(), "grad": w.grad.clone(), "unused_grad": unused.grad.clone(), "window": window}
    finally:
        dist.destroy_process_group()


def test_multirank_matches_single_process():
    manager = mp.Manager()
    out = manager.dict()
    mp.spawn(_worker, args=(_free_port(), out), nprocs=WORLD, join=True)

    # Rank 0's init everywhere.
    torch.manual_seed(0)
    w0 = torch.randn(4)
    for r in range(WORLD):
        assert torch.equal(out[r]["w"], w0)

    # Averaged grad == one process on all four prompts (mean over ranks of per-rank means).
    w = torch.nn.Parameter(w0.clone())
    _loss(w, torch.cat([_prompts(r) for r in range(WORLD)])).backward()
    for r in range(WORLD):
        torch.testing.assert_close(out[r]["grad"], w.grad)
        assert torch.equal(out[r]["unused_grad"], torch.zeros(3))

    window = out[0]["window"]
    assert window["losses"] == [1.0]
    assert window["rewards"]["correctness"] == [0.0, 0.0, 1.0, 1.0]
    assert window["timing"]["generate"] == 11.0
    assert window["comp_lens"] == [100, 101]
    assert window["zero_adv"] == 1 and window["groups"] == 4
    assert out[1]["window"] == window


def test_single_rank_window_passes_through():
    window = {"losses": [1.0], "rewards": {}, "timing": {}, "comp_lens": [], "zero_adv": 0, "groups": 0}
    assert _gather_window(window, 1) is window
