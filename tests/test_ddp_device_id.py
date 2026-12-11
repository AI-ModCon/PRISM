"""Unit tests for _resolve_ddp_device_id (src/training/distributed.py)."""

from src.training.distributed import _resolve_ddp_device_id


def test_cuda_multi_gpu_ignores_ze_affinity_mask():
    """Kestrel compute nodes export ZE_AFFINITY_MASK=0 alongside 4 visible GPUs.
    CUDA DDP must use local_rank so DDP._pre_forward does not move rank 1..3
    batches back to cuda:0."""
    env = {"CUDA_VISIBLE_DEVICES": "0,1,2,3", "ZE_AFFINITY_MASK": "0"}
    for local_rank in range(4):
        assert _resolve_ddp_device_id(f"cuda:{local_rank}", local_rank, environ=env) == local_rank


def test_cuda_single_gpu_pinned_returns_zero():
    env = {"CUDA_VISIBLE_DEVICES": "2"}
    assert _resolve_ddp_device_id("cuda:0", 2, environ=env) == 0


def test_xpu_with_ze_affinity_mask_returns_zero():
    env = {"ZE_AFFINITY_MASK": "3"}
    assert _resolve_ddp_device_id("xpu:0", 3, environ=env) == 0


def test_xpu_without_ze_affinity_mask_uses_local_rank():
    env = {"CUDA_VISIBLE_DEVICES": "0"}
    assert _resolve_ddp_device_id("xpu:2", 2, environ=env) == 2
