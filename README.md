```markdown
# MindSpeed-RL

MindSpeed-RL 是一个基于昇腾AI平台的强化学习框架，专注于大模型的强化学习训练。它提供了多种强化学习算法实现，包括 GRPO、DAPO、PPO 和 DPO 等，适用于不同场景下的模型训练需求。

## 安装指南

本版本为**预览非正式发布**版本，依赖配套如下表，安装步骤参考[安装指南](./docs/install_guide.md)

| 依赖软件 | 版本 |
|---------|------|
| Ascend AI Software Stack | 23.0.RC1 |
| Python | 3.9.x |
| PyTorch | 2.1.0 |
| VLLM | 0.4.2 |
| Ray | 2.9.3 |

## 快速入门

如何快速在昇腾训练设备上运行 MindSpeed-RL 可详见 [快速入门](./docs/algorithms/grpo.md)

## 使用指南

### 训练算法

| 算法 | 文档 | 支持模型 | 状态 |
|------|------|----------|------|
| GRPO | [Doc](./docs/algorithms/grpo.md) | Qwen2.5-7B, Qwen2.5-32B, Qwen3-8B, DeepSeek-R1-671B | Released |
| DAPO | [Doc](./docs/algorithms/dapo.md) | Qwen2.5-32B, Qwen3-30B-A3B | Preview |
| PPO | [Doc](./docs/algorithms/ppo.md) | Qwen2.5-32B | Preview |
| DPO | [Doc](./docs/algorithms/dpo.md) | Qwen3-30B-A3B | Preview |

### 效率工具

| 特性 | 文档 | 支持算法 | 状态 |
|------|------|----------|------|
| 训推共卡 | [Doc](./docs/features/integrated_worker.md) | GRPO, DAPO, PPO | Released |
| 数据调度 | [Doc](./docs/features/data_module_design.md) | GRPO, DAPO, PPO | Preview |
| 权重重切分 | [Doc](./docs/features/resharding.md) | GRPO, DAPO, PPO | Preview |
| 填充移除 | [Doc](./docs/features/remove_padding.md) | GRPO, DAPO, PPO | Preview |
| 长序列并行 | [Doc](./docs/features/context_parallel.md) | GRPO, DAPO, PPO, DPO | Preview |
| 训练监控 | [Doc](./docs/features/logging_wandb_tensorboard.md) | GRPO, DAPO, PPO | Preview |
| 性能调优 | [Doc](./docs/features/profiler.md) | GRPO, DAPO, PPO, DPO | Preview |
| 精度分析 | [Doc](./docs/features/msprobe.md) | GRPO, DAPO, PPO | Preview |
| 确定性计算 | [Doc](./docs/features/deterministic_computation.md) | GRPO, DAPO, PPO, DPO | Preview |

## 版本维护策略

| 版本 | 维护类型 | 状态 | 商用支持 | 维护截止日期 |
|------|----------|------|----------|--------------|
| 2.1.0 | 正式版本 | 商用 | 2025/12/30 | 
| 2.0.0 | 预览版本 | 预览 | 2025/9/30 |

## 安全声明

详细[安全声明](./SECURITYNOTE.md)

## 致谢

MindSpeed RL由华为公司的下列部门以及昇腾生态合作伙伴联合贡献 ：
- 华为诺亚方舟实验室
- 华为昇腾AI平台部
- 华为MindSpore实验室
- 华为云PaaS实验室

## 免责声明

本项目提供的所有内容均按"原样"提供，不提供任何形式的明示或暗示的保证，包括但不限于对特定用途的适用性和非侵权的保证。在任何情况下，华为公司及其附属公司均不对因使用本项目内容而引起的任何直接、间接、附带、特殊、惩罚性或 CONSEQUENTIAL DAMAGES（包括但不限于提供替代服务或设备的成本、业务中断、商业利润损失或数据丢失等）承担责任。

## 致 MindSpeed RL 使用者

我们欢迎所有用户使用 MindSpeed RL，并鼓励社区贡献。如果您有任何问题或建议，请随时提交 issue 或 pull request。

## 致数据集所有者

本项目使用的数据集均来自公开可用的资源，我们感谢所有数据集提供者的贡献。
```