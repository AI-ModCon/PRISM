"""Compare the experimental MatterGen XPU operations with CPU torch-scatter."""

import pytest
import torch

torch_scatter = pytest.importorskip("torch_scatter")
pytest.importorskip("mattergen")
from mattergen.xpu_pyg import scatter, scatter_add, segment_coo, segment_csr

HAS_XPU = hasattr(torch, "xpu") and torch.xpu.is_available()


@pytest.mark.parametrize("device", ["cpu", pytest.param("xpu", marks=pytest.mark.skipif(
    not HAS_XPU, reason="XPU unavailable"
))])
@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test_scatter_forward_backward(device, reduce):
    source = torch.tensor([[1., -2.], [3., 4.], [-1., 5.], [2., 1.]])
    index = torch.tensor([2, 0, 2, 0])
    ref = source.clone().requires_grad_()
    actual = source.to(device).requires_grad_()
    expected = torch_scatter.scatter(ref, index, dim=0, dim_size=4, reduce=reduce)
    result = scatter(actual, index.to(device), dim=0, dim_size=4, reduce=reduce)
    expected.square().sum().backward()
    result.square().sum().backward()
    torch.testing.assert_close(result.cpu(), expected)
    torch.testing.assert_close(actual.grad.cpu(), ref.grad)


@pytest.mark.parametrize("device", ["cpu", pytest.param("xpu", marks=pytest.mark.skipif(
    not HAS_XPU, reason="XPU unavailable"
))])
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
@pytest.mark.parametrize("values,ptr", [
    ([2, -3, 5, 7], [0, 2, 2, 4]),
    ([], [0, 0, 0]),
    ([2, 4, -1, 8], [1, 3, 4]),
])
def test_segment_csr(device, dtype, values, ptr):
    src = torch.tensor(values, dtype=dtype)
    indices = torch.tensor(ptr, dtype=torch.long)
    expected = torch_scatter.segment_csr(src, indices)
    actual = segment_csr(src.to(device), indices.to(device))
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("xpu", marks=pytest.mark.skipif(
    not HAS_XPU, reason="XPU unavailable"
))])
def test_segment_coo_and_scatter_add(device):
    src = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    index = torch.tensor([0, 0, 2, 2], dtype=torch.long)
    torch.testing.assert_close(
        segment_coo(src.to(device), index.to(device), dim_size=4).cpu(),
        torch_scatter.segment_coo(src, index, dim_size=4),
    )
    torch.testing.assert_close(
        scatter_add(src.to(device), index.to(device), dim_size=4).cpu(),
        torch_scatter.scatter_add(src, index, dim_size=4),
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("xpu", marks=pytest.mark.skipif(
    not HAS_XPU, reason="XPU unavailable"
))])
def test_segment_float_gradient(device):
    source = torch.tensor([1., -2., 3., 4.])
    ptr = torch.tensor([0, 2, 2, 4])
    ref = source.clone().requires_grad_()
    actual = source.to(device).requires_grad_()
    expected = torch_scatter.segment_csr(ref, ptr)
    result = segment_csr(actual, ptr.to(device))
    expected.square().sum().backward()
    result.square().sum().backward()
    torch.testing.assert_close(result.cpu(), expected)
    torch.testing.assert_close(actual.grad.cpu(), ref.grad)


@pytest.mark.skipif(not HAS_XPU, reason="XPU unavailable")
def test_unsupported_xpu_reductions_fail_explicitly():
    src = torch.tensor([1, 2], device="xpu")
    index = torch.tensor([0, 0], device="xpu")
    with pytest.raises(NotImplementedError, match="integer scatter mean"):
        scatter(src, index, reduce="mean")
    with pytest.raises(NotImplementedError, match="reduction"):
        scatter(src, index, reduce="max")


@pytest.mark.skipif(not HAS_XPU, reason="XPU unavailable")
def test_gemnet_triplets_with_periodic_duplicate_edges():
    from mattergen.common.gemnet.gemnet import GemNetT

    edges = torch.tensor([[2, 1, 0, 1, 2, 1, 0], [0, 0, 1, 2, 1, 0, 2]])
    expected = GemNetT.get_triplets(None, edges, torch.tensor(3))
    result = GemNetT.get_triplets(None, edges.to("xpu"), torch.tensor(3, device="xpu"))
    for actual, reference in zip(result, expected):
        torch.testing.assert_close(actual.cpu(), reference)
