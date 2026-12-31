"""Unit tests for the ported ALM Edit producer-consumer bridge."""

from __future__ import annotations

import pytest
import torch

from src.connectors import AtomsMapperProducerConsumer

pytestmark = pytest.mark.unit


def test_bridge_shapes_type_ids_and_flat_equivalence():
    torch.manual_seed(0)
    bridge = AtomsMapperProducerConsumer(
        hidden_dim=2048,
        out_dim=512,
        num_queries=16,
        depth=2,
        n_heads=8,
        source_len=136,
        n_context=128,
        out_proj_init_std=0.02,
    )
    assert bridge.type_ids[:128].eq(0).all()
    assert bridge.type_ids[128:].eq(1).all()

    x = torch.randn(2, 136, 2048)
    seq_out = bridge(x)
    flat_out = bridge(x.reshape(2, -1))
    assert seq_out.shape == (2, 16, 512)
    torch.testing.assert_close(seq_out, flat_out)


def test_bridge_zero_vs_nonzero_out_proj_gradient_behavior():
    torch.manual_seed(1)
    x_zero = torch.randn(2, 10, 32, requires_grad=True)
    zero_bridge = AtomsMapperProducerConsumer(
        hidden_dim=32, out_dim=16, num_queries=4, depth=1, n_heads=4,
        source_len=10, n_context=6, out_proj_init_std=0.0,
    )
    out0 = zero_bridge(x_zero)
    assert out0.abs().max().item() == 0.0
    out0.sum().backward()
    # Zero out_proj receives a gradient on step 0, while upstream input receives 0 until step 1.
    assert zero_bridge.out_proj.weight.grad.abs().sum() > 0
    assert x_zero.grad.abs().sum() == 0.0

    # After one optimizer update, gradients flow back into the LLM conditioning input.
    opt = torch.optim.SGD(zero_bridge.parameters(), lr=0.1)
    opt.step()
    opt.zero_grad(set_to_none=True)
    x_step1 = torch.randn(2, 10, 32, requires_grad=True)
    zero_bridge(x_step1).square().mean().backward()
    assert x_step1.grad.abs().sum() > 0

    # With nonzero out_proj_init_std, gradients flow to the input on step 0.
    x_nz = torch.randn(2, 10, 32, requires_grad=True)
    nz_bridge = AtomsMapperProducerConsumer(
        hidden_dim=32, out_dim=16, num_queries=4, depth=1, n_heads=4,
        source_len=10, n_context=6, out_proj_init_std=0.02,
    )
    nz_bridge(x_nz).square().mean().backward()
    assert x_nz.grad.abs().sum() > 0


def test_bridge_rejects_bad_dimensions():
    with pytest.raises(ValueError, match="divisible"):
        AtomsMapperProducerConsumer(hidden_dim=32, out_dim=15, n_heads=4)
    bridge = AtomsMapperProducerConsumer(
        hidden_dim=32, out_dim=16, num_queries=4, depth=1, n_heads=4, source_len=10, n_context=6
    )
    with pytest.raises(ValueError, match="expected"):
        bridge(torch.randn(1, 9, 32))
