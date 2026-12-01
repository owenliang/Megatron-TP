import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from function import f_copy, gather_columns, run_demo


# ------------------------------------------------------------ 并行线性层
class ColumnParallelLinear(nn.Module):
    """权重按输出维度切：每卡持有 [out/TP, in]。"""

    def __init__(
        self, in_features, out_features, group, bias=True, gather_output=False
    ):
        super().__init__()
        world_size = group.size()
        assert out_features % world_size == 0
        self.out_per_partition = out_features // world_size
        self.gather_output = gather_output
        self.group = group

        self.weight = nn.Parameter(torch.empty(self.out_per_partition, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.bias = nn.Parameter(torch.zeros(self.out_per_partition)) if bias else None

    def forward(self, x):
        x_parallel = f_copy(x, self.group)  # 前向不通信
        output_parallel = F.linear(x_parallel, self.weight, self.bias)  # [B,S,out/TP]
        if self.gather_output:
            return gather_columns(output_parallel, self.group)  # All-Gather
        return output_parallel  # 保持切分


# ---------------------------------------------------------------- 测试
def test_tp_linear(group, device):
    rank, world_size = group.rank(), group.size()
    H_in, H_out, batch, seq = 64, 128, 2, 4

    # weight广播给所有TP rank
    ref = nn.Linear(H_in, H_out).to(device)
    with torch.no_grad():
        dist.broadcast(ref.weight, src=0, group=group)
        dist.broadcast(ref.bias, src=0, group=group)

    # 使用TP并行的linear层,权重从单机nn.Linear复制切片
    layer = ColumnParallelLinear(H_in, H_out, group, gather_output=True).to(device)
    chunk = H_out // world_size
    with torch.no_grad():
        layer.weight.copy_(ref.weight[rank * chunk : (rank + 1) * chunk, :])
        layer.bias.copy_(ref.bias[rank * chunk : (rank + 1) * chunk])

    # 假设x已广播给所有TP rank
    x = torch.randn(batch, seq, H_in, device=device)
    with torch.no_grad():
        dist.broadcast(x, src=0, group=group)

    # TP并行的linear前向
    tp_output = layer(x)

    if group.rank() == 0:
        # 与单机的linear前向做差异验证
        ref_output = ref(x)
        max_diff = (tp_output - ref_output).abs().max().item()
        print(f"[ColumnParallel] max diff = {max_diff:.3e}")


def main():
    run_demo(test_tp_linear)


if __name__ == "__main__":
    main()
