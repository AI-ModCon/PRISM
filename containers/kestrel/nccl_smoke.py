"""NCCL fabric smoke test for the PRISM Kestrel image.

Run under torch.distributed.run, the same way PRISM training is launched
(one torchrun per node, one worker per GPU). See nccl_smoke_sif.sh.

Checks two things:
  1. correctness: all_reduce of (rank + 1) equals world * (world + 1) / 2
  2. that the fabric is in use: bus bandwidth of a large all_reduce. Across
     nodes, Slingshot gives tens of GB/s; NCCL_NET=Socket gives a few.
"""

import os
import time

import torch
import torch.distributed as dist


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    rank, world = dist.get_rank(), dist.get_world_size()

    x = torch.full((1,), float(rank + 1), device="cuda")
    dist.all_reduce(x)
    expected = world * (world + 1) / 2
    ok = x.item() == expected
    print(
        f"rank={rank}/{world} host={os.uname().nodename} local_rank={local_rank} "
        f"all_reduce={x.item()} expected={expected} {'OK' if ok else 'MISMATCH'}",
        flush=True,
    )

    nbytes = int(os.environ.get("SMOKE_BYTES", 256 * 1024 * 1024))
    iters = int(os.environ.get("SMOKE_ITERS", 20))
    buf = torch.ones(nbytes // 4, dtype=torch.float32, device="cuda")
    for _ in range(5):
        dist.all_reduce(buf)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(buf)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    busbw = nbytes / dt * 2 * (world - 1) / world / 1e9
    if rank == 0:
        print(
            f"all_reduce {nbytes / 2**20:.0f} MiB x{iters}: {dt * 1e3:.2f} ms/iter, "
            f"busbw {busbw:.1f} GB/s (world={world})",
            flush=True,
        )

    dist.destroy_process_group()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
