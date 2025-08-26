## lmhead层单独切分

### 背景

LMHead 层参数量主要由 `隐藏层维度 × 词表大小` 决定，在超大规模模型中常成为显存瓶颈。本方案通过在**词表维度 (Vocab Dimension)** 对 LMHead 进行单独 TP 切分 (`lmhead_tensor_parallel_size = N`)，使每个 RANK 仅需存储和计算 **1/N** 的参数，有效分摊计算负载并降低单卡峰值显存占用。

`vllm-ascend`支持单独针对 LMHead 模块的张量并行技术，旨在大EP场景下显著降低因庞大词表导致的内存消耗峰值，并优化每 Token 处理时间 (TPOT)。该特性同时支持单算子 (Eager Mode) 与图模式 (TorchAir) 执行模式。


### 性能收益

**性能收益：** 在 DeepSeek R1 W8A8 PD分离 Decoder 实例上，结合纯数据并行 (DP) 并启用 `lmhead_tensor_parallel_size = 8` 的配置，我们实现了：
- **TPOT 优化：** 端到端每 Token 处理时间减少 **1ms**。
- **显存节省：** 每个 NPU RANK 的峰值内存消耗显著降低 **1.48 GB**。


| LMhead_tp_size             | HBM(save) | TPOP  | QPS(two decode nodes) |
| -------------------------- | --------- | ----- | --------------------- |
| 2                          | 0.86G     | 74.86 | 6.06                  |
| 4                          | 1.29G     | 74.56 | 6.11                  |
| 8                          | 1.51G     | 74.38 | 6.13                  |
| baseline(without LMheadTP) | 0         | 75.30 | 6.08                  |

### 使能方式

rollout配置新增（同时需要使能`actor_rollout_ref.rollout.hybrid_tp.enabled=True`）：

| Name                                                              | Effect                                                                                                     | Required | Type | Constraints                                                                                                             |
| :---------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------- | :------- | :--- | :---------------------------------------------------------------------------------------------------------------------- |
| `actor_rollout_ref.rollout.hybrid_tp.lmhead_tensor_parallel_size` | Split the lm_head matrix along the column dimension (vocab_size) into `lmhead_tensor_parallel_size` pieces | No       | int  | default value is None, once this value is set, the feature will be enabled, vocab_size must be divisible by this value. |



##  O矩阵与QKV投影矩阵单独TP切分

### 背景

对于 Qwen-3 235B 等大型模型，GPU/NPU 内存限制是服务推理过程中的关键瓶颈，尤其在长序列生成场景（例如强化学习 RL 任务）中更为突出。在解码阶段，纯数据并行 (DP) 常被用于避免重复存储 KV 缓存。然而，这会禁用大型矩阵运算（如 QKV 投影和 O 投影）上的张量并行 (TP)，导致内存占用居高不下。

若对这些大型权重矩阵应用 TP 分片，内存占用可显著降低。尽管这会引入额外的通信开销，但 TP 带来的计算收益通常能抵消该成本。只要整体性能保持在可接受范围，这种权衡就具有实用价值——节省的内存支持更大的decode batch size，进而提升系统吞吐量 (TPS) 和运行效率。

当前存在两种在纯 DP 框架下进行独立 TP 分片的技术路径，需根据实际场景选择适用方案。下文将以 O 投影矩阵分片 (OTP = 2) 为例展开说明，假定 O 矩阵维度为$[h_1, h_2]$:

#### alltoall+Row-parallel split+reduce-scatter

![a2a-rs](https://youke1.picui.cn/s1/2025/08/26/68ad87730f86a.png)

- **all-to-all communication overhead**：$bsh_1\frac{OTP-1}{OTP}$

- **reduce-scatter communication overhead**：$OTPbsh_2\frac{OTP-1}{OTP}$

- **total communication overhead**：$X_1=bsh_1\frac{OTP-1}{OTP}+OTPbsh_2\frac{OTP-1}{OTP}=bs(h_1\frac{OTP-1}{OTP}+h_2(OTP-1))$

#### allgather+Column-parallel split+alltoall

![ag-a2a](https://youke1.picui.cn/s1/2025/08/26/68ad87730d678.png)

- **all-gather communication overhead**：$bsh_1(OTP-1)$

- **all-to-all communication overhead**：$bsh_2\frac{OTP-1}{OTP}$

- **total communication overhead**：$X_2=bsh_1(OTP-1)+bsh_2\frac{OTP-1}{OTP}=bs(h_1(OTP-1)+h_2\frac{OTP-1}{OTP})$

当 $h_1 > h_2$ 时（即矩阵执行**维度扩展**操作），恒有 $X_1 > X_2$。 此时采用 All-Gather + 列向切分 + All-to-All策略 可实现更低的通信开销与更优性能。

当 $h_2 > h_1$ 时（即矩阵执行**维度缩减**操作），恒有 $X_2 > X_1$。 此时采用 All-to-All+ 行向切分 + Reduce-Scatter 策略 可减少通信量并获得性能优势。


### 使能方式

rollout配置新增（同时需要使能`actor_rollout_ref.rollout.hybrid_tp.enabled=True`）：

| Name                                                               | Effect                                                                                  | Required | Type | Constraints                                                                 |
| :----------------------------------------------------------------- | :-------------------------------------------------------------------------------------- | :------- | :--- | :-------------------------------------------------------------------------- |
| `actor_rollout_ref.rollout.hybrid_tp.oproj_tensor_parallel_size`   | Split the o proj matrix along the column into `lmhead_tensor_parallel_size` pieces      | No       | int  | default value is None, once this value is set, the feature will be enabled. |
| `actor_rollout_ref.rollout.hybrid_tp.qkvproj_tensor_parallel_size` | Split the q/k/v proj matrix along the column into `qkvproj_tensor_parallel_size` pieces | No       | int  | default value is None, once this value is set, the feature will be enabled. |
