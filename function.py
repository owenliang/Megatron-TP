import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.autograd import Function

# ---------------------------------------------------------------- 通信原语
# 与 megatron/core/tensor_parallel/mappings.py 语义一致，
# 这里用最朴素的 list 版 all_gather，方便在 gloo 上跑。


def _reduce(input_, group):
    """跨 TP 组做 All-Reduce（默认 SUM）。"""
    if group.size() == 1:
        return input_
    input_ = input_.contiguous()
    torch.distributed.all_reduce(input_, group=group)
    return input_


def _split_along_last_dim(input_, group):
    """把完整张量沿最后一维均分，只保留本 rank 所在的那一片。"""
    world_size = group.size()
    if world_size == 1:
        return input_
    dim_size = input_.size(-1)
    assert (
        dim_size % world_size == 0
    ), f"last dim {dim_size} not divisible by world size {world_size}"
    input_list = torch.split(input_, dim_size // world_size, dim=-1)
    return input_list[group.rank()].contiguous()


def _gather_along_last_dim(input_, group):
    """All-Gather 各卡的列分片，按 rank 顺序沿最后一维拼接。"""
    world_size = group.size()
    if world_size == 1:
        return input_
    tensor_list = [torch.empty_like(input_) for _ in range(world_size)]
    tensor_list[group.rank()] = input_
    torch.distributed.all_gather(tensor_list, input_.contiguous(), group=group)
    return torch.cat(tensor_list, dim=-1).contiguous()


class _CopyToModelParallelRegion(Function):
    """f: 前向 Identity，反向 All-Reduce。"""

    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return input_

    @staticmethod
    def backward(ctx, grad_output):
        return _reduce(grad_output, ctx.group), None


class _ReduceFromModelParallelRegion(Function):
    """g: 前向 All-Reduce，反向 Identity。"""

    @staticmethod
    def forward(ctx, input_, group):
        return _reduce(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class _GatherFromModelParallelRegion(Function):
    """前向 All-Gather（拼接），反向 Split（切分）。"""

    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return _gather_along_last_dim(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return _split_along_last_dim(grad_output, ctx.group), None


class _ScatterToModelParallelRegion(Function):
    """前向 Split（切分），反向 All-Gather（拼接）。"""

    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return _split_along_last_dim(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return _gather_along_last_dim(grad_output, ctx.group), None


def f_copy(x, group):
    return _CopyToModelParallelRegion.apply(x, group)


def g_reduce(x, group):
    return _ReduceFromModelParallelRegion.apply(x, group)


def gather_columns(x, group):
    return _GatherFromModelParallelRegion.apply(x, group)


def scatter_columns(x, group):
    return _ScatterToModelParallelRegion.apply(x, group)


# ---------------------------------------------------------------- 分布式


def init_distributed():
    if torch.cuda.is_available():
        backend, device = "nccl", "cuda"
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        backend, device = "gloo", "cpu"
    dist.init_process_group(backend=backend)
    world_size = dist.get_world_size()
    tp_group = dist.new_group(list(range(world_size)))  # 本例 world == TP
    return tp_group, device


def _run_test(test_func):
    group, device = init_distributed()
    try:
        print(
            f"[rank {group.rank()}/{group.size()}] backend ready on {device}",
            flush=True,
        )
        test_func(group, device)
        dist.barrier()
        if group.rank() == 0:
            print(f"\n{test_func.__name__} 演示完成")
    finally:
        dist.destroy_process_group()


def _worker(rank, world_size, test_func):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    _run_test(test_func)


def run_demo(test_func):
    """在本机自动 spawn NPROC 个进程（默认 2）。"""
    n = int(os.environ.get("NPROC", "2"))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    mp.spawn(_worker, args=(n, test_func), nprocs=n, join=True)
