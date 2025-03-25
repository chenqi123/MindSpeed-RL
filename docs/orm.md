# 结果奖励模型训练

## 介绍
奖励模型（Reward Model）主要用于在基于人类反馈的强化学习（RLHF）过程中对大语言模型的回答进行评估，以使得模型生成的结果更加符合人类的喜好。结果奖励模型（Outcome Reward Model, ORM）仅对最终的结果进行评分，而不关注推理的过程。ORM 的输入是一个问题及回答，输出是该回答与问题匹配程度的评分。


ORM 结构以预训练模型为基础，将最后的 unembedding layer 替换为一个输出特征数为1的线性层 value head，将模型的输出映射为一个标量评分。

ORM 训练过程中，loss 采用以下公式计算得出：

$$
loss(\theta) = -E_{(x, y_c, y_r) \sim D} \log(\sigma(r_\theta(x, y_c) - r_\theta(x, y_r)))
$$

其中，$r_\theta(x,y)$ 表示 ORM 对该 “问题$x$-回答$y$” 的评分，$y_c$ 表示符合人类偏好的回答（chosen），$y_r$ 表示不符合人类偏好的回答（reject），$D$ 表示人工排序的 Pairwise 数据集。

## 数据集

ORM 训练使用 [Pairwise](./pairwise_dataset.md) 数据集，每条数据包含一个问题及配对的两条回答，一条是相对符合人类偏好的回答（chosen），一条是相对不符合人类偏好的回答（reject）。
常用Pairwise数据集有：

- [orca_dpo_pairs](https://huggingface.co/datasets/Intel/orca_dpo_pairs)
- [orpo-dpo-mix-40k](https://huggingface.co/datasets/mlabonne/orpo-dpo-mix-40k)
- [alpaca_messages_2k_dpo_test](https://huggingface.co/datasets/fozziethebeat/alpaca_messages_2k_dpo_test)

`Pairwise` 数据集下载可以基于网页直接下载，也可以基于命令行下载，比如：
```shell
cd dataset/
wget https://huggingface.co/datasets/Intel/orca_dpo_pairs/blob/main/orca_rlhf.jsonl
cd ..
```

使用MindSpeed-LLM仓库中的preprocess_data.py对数据进行预处理

```shell
# 请按照您的真实环境 source set_env.sh 环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh
mkdir ./pairwise_dataset

python ./preprocess_data.py \
    --input ./dataset/orca_rlhf.jsonl \
    --tokenizer-type PretrainedFromHF \
    --tokenizer-not-use-fast \
    --tokenizer-name-or-path ./model_from_hf/Meta-Llama-3-8B-Instruct/ \
    --output-prefix ./pairwise_dataset/orca_rlhf_llama3 \
    --workers 4 \
    --log-interval 1000 \
    --handler-name AlpacaStylePairwiseHandler \
    --prompt-type llama3 \
    --map-keys '{"prompt":"question", "query":"", "system":"system"}'
```

## 模型准备

目前仓上已包含Qwen2.5-7B的ORM模型训练脚本，相应模型的权重可以从huggingface获得
- [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B)
- [Qwen2.5-32B](https://huggingface.co/Qwen/Qwen2.5-32B)

Reward 模型使用奖励模型训练后的模型进行初始化。模型权重使用Megatron-mcore格式，其他格式的权重需要进行模型权重转换。以qwen2.5_7b为例

```shell
# 请按照您的真实环境 source set_env.sh 环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 设置需要的权重转换参数
python convert_ckpt.py \
       --use-mcore-models \
       --model-type GPT \
       --load-model-type hf \
       --save-model-type mg \
       --target-tensor-parallel-size 4 \
       --target-pipeline-parallel-size 2 \
       --add-qkv-bias \
       --load-dir ./model_from_hf/qwen2.5_7b_hf/ \
       --save-dir ./model_weights/qwen2.5_mcore/ \
       --tokenizer-model ./model_from_hf/qwen2.5_7b_hf/tokenizer.json \
       --model-type-hf llama2 \
       --params-dtype bf16 \
       --orm
```
## 启动训练方法

### 单机

参考[配置](#配置)，根据真实环境填写路径。进入项目目录后通过 examples/grpo_trainer_qwen25_7b.sh 启动7B模型训练（单机）

### 多机

参考[配置](#配置)，根据真实环境填写路径。 进入项目目录后通过 examples/grpo_trainer_qwen25_7b.sh 启动32B模型训练（多机）
在运行脚本前需要根据真实环境配置脚本中的环境变量

- MASTER_ADDR 主节点的IP
- MASTER_PORT 主节点的端口
- NNODES 参与训练的节点数
- NODE_RANK 该节点在集群内对应的RANK
- GLOO_SOCKET_IFNAME 本机IP对应的网卡名
- TP_SOCKET_IFNAME，HCCL_SOCKET_IFNAME 可与 GLOO_SOCKET_IFNAME 配置成一样的

### 配置

- tokenizer_name_or_path 需配置为 tokenizer对应路径
- data_path 需配置为 \<path\>/\<data prefix\> 的形式，需要保证加载的 bin 文件的文件名为`<data_prefix>_packed_(.*)_document(.*)`

## 参考文献

- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) 