# TP=2 计算图

## 1. [tp_linear.py](tp_linear.py)：Column 切分，All-Gather 拼接

输入 `X=[2,4,64]`，完整权重 `W=[128,64]`、bias `b=[128]`。rank 0 广播输入和参考参数，两卡分别复制前、后 64 个输出通道的参数。

图中把 `batch×seq=8` 视为矩阵行数；PyTorch 权重为 `[out,in]`，所以 Linear 计算为 `X @ W.T + b`。

### 前向

```mermaid
flowchart TB
    LX["初始化 Broadcast：rank 0 → rank 1<br/>完整 X [2,4,64]"]

    subgraph L0["TP rank 0"]
        direction TB
        LX0["完整 X [2,4,64]，矩阵 [8,64]<br/>f_copy：恒等，无通信"]
        LW0["权重 W0 [64,64]；b0 [64]<br/>负责输出通道 0:64"]
        LM0["本地 Linear：Y0 = X × W0.T + b0<br/>[8,64] × [64,64] → [8,64]<br/>Y0 [2,4,64]"]
        LY0["完整 Y [2,4,128]<br/>矩阵 [8,128]"]
    end

    subgraph L1["TP rank 1"]
        direction TB
        LX1["完整 X [2,4,64]，矩阵 [8,64]<br/>f_copy：恒等，无通信"]
        LW1["权重 W1 [64,64]；b1 [64]<br/>负责输出通道 64:128"]
        LM1["本地 Linear：Y1 = X × W1.T + b1<br/>[8,64] × [64,64] → [8,64]<br/>Y1 [2,4,64]"]
        LY1["完整 Y [2,4,128]<br/>矩阵 [8,128]"]
    end

    LG["All-Gather：gather_columns<br/>按 rank 顺序沿最后一维拼接<br/>Y = concat(Y0,Y1)，形状 [2,4,128]"]

    LX --> LX0
    LX --> LX1
    LX0 --> LM0
    LW0 --> LM0
    LX1 --> LM1
    LW1 --> LM1
    LM0 -->|"分片 Y0 [2,4,64]"| LG
    LM1 -->|"分片 Y1 [2,4,64]"| LG
    LG --> LY0
    LG --> LY1

    classDef local fill:#eef6ff,stroke:#3973ac,color:#18324d;
    classDef comm fill:#fff0d9,stroke:#c07816,color:#603500;
    classDef init fill:#f3ebff,stroke:#8560b0,color:#432766;
    class LX0,LW0,LM0,LY0,LX1,LW1,LM1,LY1 local;
    class LG comm;
    class LX init;
```

`gather_output=True`：All-Gather 拼接两份不同的输出分片，两卡都得到完整 `Y`。当前测试只执行前向。

## 2. [tp_ffn.py](tp_ffn.py)：Column → GELU → Row

FFN 为 `64 → 256 → 64`，完整权重 `W1=[256,64]`、`W2=[64,256]`。广播参考参数后，Column 切 `W1` 的输出维度，Row 切 `W2` 的输入维度，两卡各负责 128 个中间通道。

### 前向

```mermaid
flowchart TB
    FX["初始化 Broadcast：rank 0 → rank 1<br/>完整 X [2,4,64]"]

    subgraph F0["TP rank 0：中间通道 0:128"]
        direction TB
        FX0["完整 X [2,4,64]，矩阵 [8,64]<br/>f_copy：恒等，无通信"]
        FC0["Column：Z0 = X × W1_0.T + b1_0<br/>W1_0 [128,64]；b1_0 [128]<br/>[8,64] × [64,128] → [8,128]<br/>Z0 [2,4,128]"]
        FA0["本地 GELU：A0 = GELU(Z0)<br/>A0 [2,4,128]，矩阵 [8,128]"]
        FR0["Row：P0 = A0 × W2_0.T<br/>W2_0 [64,128]，此处不加 bias<br/>[8,128] × [128,64] → [8,64]<br/>部分和 P0 [2,4,64]"]
        FY0["归约结果 + 完整 b2 [64]<br/>Y [2,4,64]，矩阵 [8,64]"]
    end

    subgraph F1["TP rank 1：中间通道 128:256"]
        direction TB
        FX1["完整 X [2,4,64]，矩阵 [8,64]<br/>f_copy：恒等，无通信"]
        FC1["Column：Z1 = X × W1_1.T + b1_1<br/>W1_1 [128,64]；b1_1 [128]<br/>[8,64] × [64,128] → [8,128]<br/>Z1 [2,4,128]"]
        FA1["本地 GELU：A1 = GELU(Z1)<br/>A1 [2,4,128]，矩阵 [8,128]"]
        FR1["Row：P1 = A1 × W2_1.T<br/>W2_1 [64,128]，此处不加 bias<br/>[8,128] × [128,64] → [8,64]<br/>部分和 P1 [2,4,64]"]
        FY1["归约结果 + 完整 b2 [64]<br/>Y [2,4,64]，矩阵 [8,64]"]
    end

    FG["All-Reduce SUM：g_reduce<br/>P = P0 + P1，形状 [2,4,64]<br/>两个 rank 都得到完整归约结果"]

    FX --> FX0
    FX --> FX1
    FX0 --> FC0
    FC0 --> FA0
    FA0 --> FR0
    FX1 --> FC1
    FC1 --> FA1
    FA1 --> FR1
    FR0 -->|"P0 [2,4,64]"| FG
    FR1 -->|"P1 [2,4,64]"| FG
    FG --> FY0
    FG --> FY1

    classDef local fill:#eef6ff,stroke:#3973ac,color:#18324d;
    classDef comm fill:#fff0d9,stroke:#c07816,color:#603500;
    classDef init fill:#f3ebff,stroke:#8560b0,color:#432766;
    class FX0,FC0,FA0,FR0,FY0,FX1,FC1,FA1,FR1,FY1 local;
    class FG comm;
    class FX init;
```

Column 不 Gather，GELU 和 Row 直接处理各自的分片。前向仅一次 All-Reduce，合并部分和 `P0+P1` 后再加完整 `b2`。
