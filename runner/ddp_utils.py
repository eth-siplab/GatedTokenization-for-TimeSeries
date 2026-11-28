"""
DDP setup/teardown, seeding, distributed communication helpers.
"""

import os
import random
import numpy as np

import torch
import torch.distributed as dist


def ddp_setup():
    dist.init_process_group(backend="nccl", init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    return rank, local_rank, world_size, device


def ddp_cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main(rank: int) -> bool:
    return rank == 0


def set_seed(
    seed: int,
    deterministic: bool = False,
    deterministic_strict: bool = False,
    cudnn_benchmark: bool = False,
    allow_tf32: bool = False,
):
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = bool(cudnn_benchmark and not deterministic)
    torch.backends.cudnn.deterministic = bool(deterministic)

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)

    if deterministic:
        # Required for deterministic CUDA GEMM kernels on many setups.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(
                True, warn_only=not bool(deterministic_strict)
            )
        except TypeError:
            torch.use_deterministic_algorithms(True)
    else:
        torch.use_deterministic_algorithms(False)


def allreduce_sum_(x: torch.Tensor):
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


@torch.no_grad()
def gather_1d_variable(x_1d: torch.Tensor) -> torch.Tensor:
    """Gather 1D tensor from all ranks even if lengths differ."""
    x_1d = x_1d.contiguous().view(-1)
    n_local = torch.tensor([x_1d.numel()], device=x_1d.device, dtype=torch.long)

    n_all = [torch.zeros_like(n_local) for _ in range(dist.get_world_size())]
    dist.all_gather(n_all, n_local)
    sizes = [int(t.item()) for t in n_all]
    max_n = max(sizes) if sizes else int(n_local.item())

    if x_1d.numel() < max_n:
        pad = torch.zeros(max_n - x_1d.numel(), device=x_1d.device, dtype=x_1d.dtype)
        x_pad = torch.cat([x_1d, pad], dim=0)
    else:
        x_pad = x_1d

    gather_list = [torch.empty_like(x_pad) for _ in range(dist.get_world_size())]
    dist.all_gather(gather_list, x_pad)

    out = []
    for t, n in zip(gather_list, sizes):
        out.append(t[:n].detach().cpu())
    return torch.cat(out, dim=0)


@torch.no_grad()
def pearsonr_cpu(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.float()
    y = y.float()
    if x.numel() < 2:
        return float("nan")
    xm = x.mean()
    ym = y.mean()
    xv = x - xm
    yv = y - ym
    denom = torch.sqrt((xv * xv).sum()) * torch.sqrt((yv * yv).sum())
    if denom.item() == 0.0:
        return float("nan")
    return float((xv * yv).sum().item() / denom.item())


def move_batch_to_device(sample, device):
    if torch.is_tensor(sample):
        return sample.to(device, non_blocking=True).float()
    if isinstance(sample, (list, tuple)):
        return [move_batch_to_device(s, device) for s in sample]
    if isinstance(sample, dict):
        return {k: move_batch_to_device(v, device) for k, v in sample.items()}
    return sample
