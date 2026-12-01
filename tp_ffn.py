import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from function import g_reduce, run_demo, scatter_columns
from tp_linear import ColumnParallelLinear


class RowParallelLinear(nn.Module):
    """权重按输入维度切：每卡持有 [out, in/TP]。"""

    def __init__(
        self, in_features, out_features, group, bias=True, input_is_parallel=True
    ):
        super().__init__()
        world_size = group.size()
        assert in_features % world_size == 0
        self.in_per_partition = in_features // world_size
        self.input_is_parallel = input_is_parallel
        self.group = group

        self.weight = nn.Parameter(torch.empty(out_features, self.in_per_partition))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x):
        if self.input_is_parallel:
            x_parallel = x
        else:
            x_parallel = scatter_columns(x, self.group)
        output_parallel = F.linear(x_parallel, self.weight)  # 部分和 [B,S,out]
        output = g_reduce(output_parallel, self.group)  # All-Reduce
        if self.bias is not None:
            output = output + self.bias  # bias 在归约之后加
        return output


class FFN(nn.Module):
    """非 TP 的 FFN：Linear → GELU → Linear。"""

    def __init__(self, hidden_size, ffn_hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, ffn_hidden_size)
        self.fc2 = nn.Linear(ffn_hidden_size, hidden_size)

    def forward(self, x):
        h = self.fc1(x)
        h = F.gelu(h)
        return self.fc2(h)


class ParallelFFN(nn.Module):
    """Column → 激活 → Row 三明治：前向 1 次 All-Reduce，反向 1 次。"""

    def __init__(self, hidden_size, ffn_hidden_size, group):
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            hidden_size, ffn_hidden_size, group, gather_output=False
        )
        self.fc2 = RowParallelLinear(
            ffn_hidden_size, hidden_size, group, input_is_parallel=True
        )

    def forward(self, x):
        h = self.fc1(x)  # [B,S,4H/TP]
        h = F.gelu(h)  # 本地逐元素
        return self.fc2(h)  # All-Reduce → [B,S,H]


# ---------------------------------------------------------------- 测试


def test_tp_ffn(group, device):
    rank, world_size = group.rank(), group.size()
    H, H_ffn, batch, seq = 64, 256, 2, 4

    # 以 rank 0 的输入为准，广播后再创建独立的 TP 输入计算图。
    x_ref = torch.randn(batch, seq, H, device=device, requires_grad=True)
    with torch.no_grad():
        dist.broadcast(x_ref, src=0, group=group)
    x_tp = x_ref.detach().clone().requires_grad_(True)

    # 同步两层完整参考权重
    ref_ffn = FFN(H, H_ffn).to(device)
    with torch.no_grad():
        dist.broadcast(ref_ffn.fc1.weight, src=0, group=group)
        dist.broadcast(ref_ffn.fc1.bias, src=0, group=group)
        dist.broadcast(ref_ffn.fc2.weight, src=0, group=group)
        dist.broadcast(ref_ffn.fc2.bias, src=0, group=group)

    # 各 rank 复制自己负责的权重分片
    ffn = ParallelFFN(H, H_ffn, group).to(device)
    chunk = H_ffn // world_size
    with torch.no_grad():
        ffn.fc1.weight.copy_(ref_ffn.fc1.weight[rank * chunk : (rank + 1) * chunk, :])
        ffn.fc1.bias.copy_(ref_ffn.fc1.bias[rank * chunk : (rank + 1) * chunk])
        ffn.fc2.weight.copy_(ref_ffn.fc2.weight[:, rank * chunk : (rank + 1) * chunk])
        ffn.fc2.bias.copy_(ref_ffn.fc2.bias)

    # TP并行ffn
    tp_out = ffn(x_tp)
    tp_out.sum().backward()

    if group.rank() == 0:
        # 与单机的ffn前向做差异验证
        ref_out = ref_ffn(x_ref)
        ref_out.sum().backward()

        fwd_diff = (tp_out - ref_out).abs().max().item()
        dx_diff = (x_tp.grad - x_ref.grad).abs().max().item()
        ref_dw1 = ref_ffn.fc1.weight.grad[rank * chunk : (rank + 1) * chunk, :]
        ref_dw2 = ref_ffn.fc2.weight.grad[:, rank * chunk : (rank + 1) * chunk]
        d_w1 = (ffn.fc1.weight.grad - ref_dw1).abs().max().item()
        d_w2 = (ffn.fc2.weight.grad - ref_dw2).abs().max().item()

        print(f"[FFN] forward   max diff = {fwd_diff:.3e}")
        print(f"[FFN] dX        max diff = {dx_diff:.3e}")
        print(f"[FFN] dW1/dW2   max diff = {d_w1:.3e} / {d_w2:.3e}")


def main():
    run_demo(test_tp_ffn)


if __name__ == "__main__":
    main()
