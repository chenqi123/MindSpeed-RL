# 基于MindSpore AI框架的DeepSeek-R1-Zero-Qwen2.5-32B使用指南

R1-Zero 模型是使用 base 模型，基于 GPRO+ 规则奖励打分进行训练，本篇工作基于 MindSpore AI 框架使用 Qwen2.5-32B 模型复现 DeepSeek-R1-Zero 在 Math 领域的工作。

## 整体流程图

![整体流程图](../../../sources/images/r1_zero/r1_zero_roadmap.png)

## 复现效果

### 训练细节

我们使用 Qwen-2.5-32B base 模型在 deepscaler 数据集上训练，使用标准的格式奖励和准确性奖励，训练超参如下：

|  迭代  | 学习率 |  gbs  |  采样数 | 温度 |  kl-coef | 输入长度 | 输出长度 | 规则奖励 | 奖励模型 |
|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| 500 | 1e-6 (constant) |  32  |  8  |  1.0  |  0.001  |  2048  |  2048  |  base_acc  | - |

**训练过程记录如下：**

**Reward曲线：**

![Reward曲线]()


**Response length曲线：**

![esponse length曲线]()

## 环境配置

配置基于MindSpore AI框架的MindSpeed-RL基础环境以及准备代码，参考[安装指南](../install_guide.md)

## 模型选择

[Qwen2.5-32B](https://huggingface.co/Qwen/Qwen2.5-32B)
该模型指令遵从度高，有一定概率能引导模型输出`<think>...</think><answer>...$\boxed{}</answer>`格式回复，训练曲线符合预期，在评测集上提升较大。

### 权重转换

在进行RL训练之前，模型需要从HuggingFace权重转换为megatron权重，可参考[**权重转换部分**](../algorithms/grpo_ms.md)

```bash
# 设置需要的权重转换参数
# 全共卡方案actor和ref model使用TP4PP1，将脚本里改成TP4PP1配置
bash examples/ckpt/ckpt_convert_qwen25_hf2mcore.sh

# 训练完后如需要转回HF格式
bash examples/ckpt/ckpt_convert_qwen25_mcore2hf.sh
```

## 模板构造

- R1-Zero复现需要在数据处理时加上prompt模板激发`<think>...</think><answer>...$\boxed{}</answer>`

```
<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nA conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>Put your final answer within \\boxed{}.\n{你真正的问题}<|im_end|>\n<|im_start|>assistant\n{模型真正的回答}
```

- 以上为默认的qwen_r1模板，根据模型和数据的不同，用户可以在`configs/model/templates.json`添加自己的**自定义模板**

## 数据集
对于32B模型我们使用DeepScale 40K来训练

- [**DeepScaler**](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset/tree/main)

### 数据预处理

需要先配置数据处理的 yaml 文件(configs/datasets/deepscaler.yaml)
自定义数据集需要设置 --map-keys 映射，或重写自定义 handler ；具体参考[**数据集处理部分**](../algorithms/grpo_ms.md)

**Qwen2.5-32B**

- 处理的时候默认使用qwen_r1的模板

  ```shell
  # 启动转换
  bash examples/data/preprocess_data.sh deepscaler
  ```

## 打分器

DeepSeek-R1-Zero训练的过程中仅使用了基于程序的打分器而没有使用ORM，我们在数学领域上的打分逻辑分为以下几个部分：

![打分逻辑](../../../sources/images/r1_zero/rule_reward.png)

## 训练

### 背景

传统的 PPO 中需要一个通过广义优势估计（Generalized Advantage Estimation）计算得到的 advantage，并依赖于和 reward model 同结构的需要同步训练的 critic model 计算得到价值函数(V)

GRPO 通过分组采样 n 个输出，利用组内的平均奖励作为基线计算每个输出在组内的相对奖励，并基于相对奖励计算优势值，从而避免了引入额外的价值网络（critic model）

![价值网络](../../../sources/images/r1_zero/grpo.png)

DeepSeek-R1-Zero 的训练过程使用 GRPO 算法，将 ORM（结果奖励模型）替换为基于规则的打分器。

### 配置准备

### 手动启动训练

与基于 ray 的其他强化训练一样，多机需要先在主节点初始化 ray：

```shell
# 创建一个集群，端口6344，dashboard端口8260
ray start --head --port 6344 --dashboard-host=0.0.0.0 --dashboard-port=8260
```

随后，在其他节点加入主节点的集群：

```shell
# IP_ADDRESS 处填写主节点 IP 地址
ray start --address="IP_ADDRESS:6344"
```

最后，在主节点上启动训练：

```shell
export HCCL_CONNECT_TIMEOUT=1800
export CUDA_DEVICE_MAX_CONNECTIONS=1

python cli/train_grpo.py --config-name grpo_qwen25_32b_A3.yaml | tee logs/r1_zero_qwen25_32b_full.log
```

### 脚本启动训练

[**参数配置具体含义参考**](../algorithms/grpo_ms.md)
```shell
# 主节点 在脚本文件中修改节点数、每个节点的卡数以及主节点的IP地址
bash examples/grpo/grpo_trainer_qwen25_32b.sh
```

```shell
# 其余子节点 在脚本文件中修改节点数、每个节点的卡数以及主节点的IP地址
bash examples/grpo/grpo_trainer_qwen25_32b.sh
```


***注意：所有节点的代码、权重、数据等路径的层级要保持一致，且启动ray的时候都位于MindSpeed-RL目录下***
