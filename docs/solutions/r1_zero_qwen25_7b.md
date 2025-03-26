# DeepSeek-R1-Zero(qwen25-7b)
R1-Zero模型是使用base模型，基于GPRO+规则奖励打分进行训练，本篇工作使用Qwen25-7B模型复现DeepSeek-R1-Zero在Math领域的工作，使用双机A2，耗时1.037天。

## 整体流程示意图
![](../../sources/images/R1-Zero/r1_zero_roadmap.png)


## 复现效果
### 训练细节
    我们使用Qwen-2.5-7B base模型在deepscaler数据集上训练，使用标准的格式奖励和准确性奖励，训练超参如下：
|  迭代  | 学习率 |  gbs  |  采样数 | 温度 |  kl-coef | 输入长度 | 输出长度 | 规则奖励 | 奖励模型 |
|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| 280 | 5e-7 (cosine) |  64  |  8  |  0.8  |  0.0001  |  1024  |  2048  |  base_acc  | - |

**训练过程用tensorboard记录如下：**
![](../../sources/images/R1-Zero/qwen7b_curses.png)


### 评测结果
|              Model              | MATH 500 (Pass@1) | AIME24  (Avg@32) | GPQA Diamond (Avg@32) |
|:-------------------------------:|:-----:|:-----:|:-----:|
| Qwen-2.5-7B | 54.4 | 6.6 | 27.7 |
| Open-R1 | 69 | - | - |
| **Qwen-2.5-7B + MindSpeed-RL** | **70.6** | **16.2** | **37.3** |


### Aha-Moment
我们观察到经过30iter后模型就能出现Aha-Moment，取典型样例如下：

- **训练前**

  ![](../../sources/images/R1-Zero/normal_answer.png)
- **训练后**

  ![](../../sources/images/R1-Zero/aha_moment.png)


## 环境配置
配置MindSpeed-RL基础环境以及准备代码，参考[安装指南](../install_guide.md)

## 模型选择
* Qwen2.5-Math-7B
我们先尝试了该模型，发现模型在初始prompt上对数学类问题的回复存在代码文字混用，中英文混杂的情况；当加了回复格式的约束指令后，没法引导出模型按`<think></think><answer></answer>`格式回复，且回复变得容易重复且难以读懂。

* Qwen2.5-7B
该模型指令遵从度高，有一定概率能引导模型输出`<think>...</think><answer>...$\boxed{}</answer>`格式回复，训练曲线符合预期，在评测集上提升较大。

### 权重转换
在进行RL训练之前，模型需要从HuggingFace权重转换为megatron权重

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 设置需要的权重转换参数

# actor使用TP2PP4
python cli/convert_ckpt.py \
       --use-mcore-models \
       --model-type GPT \
       --load-model-type hf \
       --save-model-type mg \
       --target-tensor-parallel-size 2 \                    <-- tp切分策略
       --target-pipeline-parallel-size 4 \                  <-- pp切分策略
       --add-qkv-bias \
       --load-dir ./ckpt/qwen25-7B \                        <-- 加载hf权重的路径
       --save-dir ./ckpt \                                  <-- 保存转换后权重的路径
       --tokenizer-model ./ckpt/qwen25-7B/tokenizer.json \  <-- 分词器
       --model-type-hf llama2 \
       --params-dtype bf16 

# reference使用TP4PP1
python cli/convert_ckpt.py \
       --use-mcore-models \
       --model-type GPT \
       --load-model-type hf \
       --save-model-type mg \
       --target-tensor-parallel-size 4 \                    <-- tp切分策略
       --target-pipeline-parallel-size 1 \                  <-- pp切分策略
       --add-qkv-bias \
       --load-dir ./ckpt/qwen25-7B \                        <-- 加载hf权重的路径
       --save-dir ./ckpt \                                   <-- 保存转换后权重的路径
       --tokenizer-model ./ckpt/qwen25-7B/tokenizer.json \  <-- 分词器
       --model-type-hf llama2 \
       --params-dtype bf16 
```


## 模板构造

**Qwen2.5-Math-7B** [[**下载**]](https://huggingface.co/Qwen/Qwen2.5-Math-7B)

* 本身指令遵从度低，仅使用官方系统模板，不做格式要求
  ```
  <|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>user\n{你真正的问题}<|im_end|>\n<|im_start|>assistant\n{模型真正的回答}
  ```

**Qwen2.5-7B** [[**下载**]](https://huggingface.co/Qwen/Qwen2.5-7B)

* 需要编写prompt模板激发`<think>...</think><answer>...$\boxed{}</answer>`
  ```
  <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nA conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>Put your final answer within \\boxed{}.\n{你真正的问题}<|im_end|>\n<|im_start|>assistant\n{模型真正的回答}
  ```


## 数据集
对于7B模型应使用难度适中的数据集，所以我们使用Orz math 57K来训练

* [**Orz**](https://huggingface.co/datasets/pe-nlp/orz_math_57k)

**Qwen2.5-Math-7B**

* 处理的时候默认使用qwen_math_r1的模板

  ```
  python ./preprocess_data.py \
          --input ./dataset/orz/train-00000-of-00001.parquet \
          --tokenizer-name-or-path ./models/Qwen2.5-Math-7B \
          --output-prefix ./dataset/orz/data \
          --handler-name R1AlpacaStyleInstructionHandler \
          --tokenizer-type PretrainedFromHF \
          --workers 4 \
          --log-interval 1000 \
          --prompt-type qwen_math_r1 \
          --dataset-additional-keys labels \
          --map-keys '{"prompt":"problem", "query":"", "response": "answer", "system":""}' \

  ```

**Qwen2.5-7B**
* 处理的时候默认使用qwen_r1的模板

  ```
  python ./preprocess_data.py \
          --input ./dataset/orz/train-00000-of-00001.parquet \
          --tokenizer-name-or-path ./models/Qwen2.5-7B-Instruct \
          --output-prefix ./dataset/orz/data \
          --handler-name R1AlpacaStyleInstructionHandler \
          --tokenizer-type PretrainedFromHF \
          --workers 4 \
          --log-interval 1000 \
          --prompt-type qwen_r1 \
          --dataset-additional-keys labels \
          --map-keys '{"prompt":"problem", "query":"", "response": "answer", "system":""}' \

  ```

## 打分器
DeepSeek-R1-Zero训练的过程中仅使用了基于程序的打分器而没有使用ORM，我们在数学领域上的打分逻辑分为以下几个部分：

![](../../sources/images/R1-Zero/rule_reward.png)

## 训练
### 背景
```
传统的PPO中需要一个通过广义优势估计（Generalized Advantage Estimation）计算得到的advantage，并依赖于和reward model同结构的需要同步训练的critic model计算得到价值函数(V)
```

```
GRPO通过分组采样n个输出，利用组内的平均奖励作为基线计算每个输出在组内的相对奖励，并基于相对奖励计算优势值，从而避免了引入额外的价值网络（critic model）
```
![](../../sources/images/R1-Zero/grpo.png)

DeepSeek-R1-Zero的训练过程使用GRPO算法，将ORM（结果奖励模型）替换为基于规则的打分器。

### 配置准备

模型结构的配置文件位于configs/model下，训练配置文件位于configs/目录下，我们以qwen2.5-7b为例[grpo_trainer_qwen25_7b_r1_zero.yaml]，该配置用到了16卡，为了进一步加速可以不断增加推理DP的数量。以下为参数配置：

```yaml
defaults:
  - model:
      - qwen25-7b                        <-- 网络结构需要定义在model目录的yaml文件下

megatron_training:
  global_batch_size: 64                   <-- 经过多少样本后acotr-train和rollout权重同步
  ...
  dataset_additional_keys: ['labels',]    <-- 使用打分器时需要的额外字段

actor_config:
  model: qwen25-7b
  micro_batch_size: 1          <-- 训练的mbs
  ...
  lr: 5e-7
  lr_decay_style: cosine     <-- 学习率衰减方式
  min_lr: 5e-8
  weight_decay: 0.0            <-- 正则化强度系数
  lr_warmup_fraction: 0.0      <-- 控制学习率预热
  ...
  no_load_optim: false         <-- 续训加载优化器状态
  no_load_rng: false           <-- 续训加载数据随机数生成器
  no_save_optim: false         <-- 保存权重时同时保存优化器状态
  no_save_rng: false           <-- 保存权重时同时保存数据随机数生成器

ref_config:
  model: qwen25-7b
  ...

reward_config:
  model: qwen25_7b
  ...

rl_config:
  blocking: false              <-- 开启异步流水
  ...
  adv_estimator: group_norm    <-- 优势计算方法
  mini_batch_size: 512         <-- 训练更新梯度的bs, 一般为gbs*n_samples_per_prompt
  ...
  max_prompt_length: 1024      <-- 最大的prompt长度
  clip_ratio: 0.2              <-- 策略裁剪比例
  shuffle_minibatch: false     <-- 策略裁剪比例
  n_samples_per_prompt: 8      <-- GRPO中一个group内生成的response条数
  colocate_actor_ref: false
  colocate_all_models: false
  rule_reward: true                              <-- 开启规则奖励
  verifier_function: ["base_acc"]                <-- 规则奖励模型方法
  verifier_weight: [1.0]                         <-- 规则奖励模型权重
  use_tensorboard: true                          <-- 开启tensorboard日志功能
  actor_resource:                                <-- actor worker资源分配
    num_npus: 8 
  reference_resource:                            <-- ref worker资源分配
    num_npus: 8                                

generate_config:
  trust_remote_code: true            <-- tokenizer相关配置

  infer_tensor_parallel_size: 2      <-- 推理时的并行配置
  infer_pipeline_parallel_size: 1
  infer_expert_parallel_size: 1

  max_num_seqs: 128                  <-- vllm 推理并发最大样本限制
  max_num_batched_tokens: 128000     <-- vllm 推理并发最大token限制
  max_model_len: 4096
  dtype: "bfloat16"
  gpu_memory_utilization: 0.9
  offload_train_optimizer: true      <-- 卸载训练节点优化器
  offload_train_grad: true           <-- 卸载训练节点梯度
  offload_train_param: true          <-- 卸载模型权重

  sampling_config:                   <-- vllm 采样配置
    max_tokens: 3072                 <-- 单条response最大生成token数量
    logprobs: 1                      <-- 是否生成logprobs
    max_tokens: 3072
    top_p: 0.9
    top_k: 50
    min_p: 0.01
    temperature: 0.8
    detokenize: false
  ...

```

### 手动启动训练
与基于ray的其他强化训练一样，我们多机需要先在主节点初始化ray：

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

python cli/train_grpo.py --config-name grpo_trainer_qwen25_7b_r1_zero.yaml | tee logs/r1_zero_qwen25_7b_full.log
```

### 脚本启动训练

```shell
# 主节点
bash examples/r1/qwen25/r1_zero_qwen25_7b_master.sh grpo_trainer_qwen25_7b_r1_zero.yaml
```

```shell
# 其余子节点
bash examples/r1/qwen25/r1_zero_qwen25_7b_worker.sh
```


***注意：所有节点的代码、权重、数据等路径的层级要保持一致，且启动ray的时候都位于MindSpeed-RL目录下***
