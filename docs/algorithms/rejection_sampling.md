# rejection sampling算法

rejection sampling拒绝采样算法实现参考了[OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)库的拒绝采样算法，不同点有：
- 1）增加了具有参考答案的数学类问题的支持
- 2）判别式结果奖励模型（ORM）替换为判别效果更好的生成式奖励模型（GenRM），GenRM使用vllm进行推理。 
- 3）支持多实例vllm
- 4）支持规则打分和过滤


rejection sampling拒绝采样算法由两部分组成：
- 1）step1：基于vllm的批量回答生成，给定一个prompt，LLM模型输出N个回答。
- 2）step2：通过奖励模型对每个回答进行打分，筛选得到得分最高的回答。


## 应用场景
-  拒绝采样作为高质量数据生成+筛选工具，选择出好样本，喂给sft进行微调。
   直接由模型生成的数据中会携带一些差样本，往往少量差样本会给模型sft微调带来极大负面影响，拒绝采样能够替代人工数据生成+数据删选步骤，带给sft质量更优的数据。  


## 使用说明


### Step1：vllm批量推理示例

vllm批量推理需配置以下参数：
- **`task`**
  设置为generate_vllm， generate_vllm为批量推理阶段，rejection_sampling为奖励模型拒绝采样阶段
- **`iter`**
  可选使用数据切片(iter、rollout-batch-size)或最长长度进行数据挑选，
  iter >= 0时，对iter * rollout_batch_size: (iter+1) * rollout_batch_size范围内的数据集进行切片，
  iter为None或<0时，使用最长长度进行数据挑选， 默认为0
- **`rollout-batch-size`**
  当 iter >= 0 时必选，批量推理的样本数目
- **`max-samples`**
  可选，当 iter < 0 时必选，最大样本数目
- **`best-of-n`**
  必选，一个prompt推理N次
- **`model_path`**
  必选，LLM模型的路径，模型为hf格式
- **`dataset_path`**
  必选，数据集路径,可以使用 'data_type@data_dir' 方式指定，例如 'parquet@./data'
- **`output-path`**
  必选，结果保存路径， 保存为json格式。
- **`map-keys`**
  必选，配置字段映射来使用数据集，prompt字段必须，gt_answer字段可选
- **`apply-chat-template`**
  可选，使用tokenizer进行apply_chat_template
- **`input-template`**
  可选，可外部输入指定template格式
- **`num_vllm_instances`**
  可选，num_vllm_instances实例数目，默认为1
- **`filter_by_rules`**
  可选，是否开启规则打分及过滤，默认为不开启
- **`accept_score`**
  可选，规则得分阈值，当开启规则打分及过滤时，过滤掉阈值以下的样本，默认为0.5
- **`verifier_function`**
  可选，选择使用的规则奖励方法，例如["acc", "strict_format"] 
- **`verifier_weight`** 
  可选，配置规则奖励权重，例如[1.0, 1.0]
- **`verifier_parallel`** 
  可选，规则奖励并行数，默认为4
- **`verifier_timeout`**
  可选，单条规则评分耗时限制，默认为120

除上述参数外，还需配置vllm推理参数：
- **`infer_tensor_parallel_size`**
  推理时模型tensor并行数，默认为1
- **`max_new_tokens`**
  生成输出的最大token数量，默认为1024
- **`max_num_seqs`**
  同时处理的最大序列数，默认为64
- **`top_p`**
  核采样的累积概率阈值，默认为0.8
- **`top_k`**
  采样时考虑的最高概率token的数量，默认为5
- **`temperature`**
  控制预测随机性的温度参数，默认为0.5
- **`repetition_penalty`**
  重复惩罚系数，默认为1.0
- **`seed`**
  随机数种子，默认为1234

  
模型可以用 弱模型（经初步sft微调后的模型），也可以用强模型（Instruct模型）。  
以 qwen2.5-7B-Instruct模型 和 [math_level3to5_data_processed_with_qwen_prompt 数据集](https://huggingface.co/datasets/pe-nlp/math_level3to5_data_processed_with_qwen_prompt) 为例。
#### 单机启动
batch_generate_vllm_qwen25_7b.yaml文件配置如下，其中模型输入为hf格式，数据集为原parquet格式，单机8卡启动4个实例，每个实例占2卡，开tp=2。  
```yaml
rj_config:
  task: generate_vllm
  model_path: /model_from_hf/Qwen2.5-7B-Instruct
  dataset_path: parquet@/data/pe-nlp/math_level3to5_data_processed_with_qwen_prompt
  output_path: generate_output.jsonl
  map_keys: '{"prompt":"input","gt_answer":"gt_answer","response":""}'
  iter: 0
  rollout_batch_size: 20
  best_of_n: 8
  num_vllm_instances: 4

  sampling_config:
    infer_tensor_parallel_size: 2
    max_new_tokens: 2048
    max_num_seqs: 64
    temperature: 0.7
    repetition_penalty: 1.05
    top_p: 0.8
    top_k: 20
    seed: 1234
```
```shell
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HYDRA_FULL_ERROR=1

python cli/rejection_sampling.py --config-name "batch_generate_vllm_qwen25_7b"
```

#### 多机启动
多机运行程序时，需要首先进入对应目录，并激活conda或docker环境。
然后，在主节点上启动 Ray 集群：
```shell
# 创建一个集群，端口6344，dashboard端口8260，有8个NPU
ray start --head --port 6344 --dashboard-host=0.0.0.0 --dashboard-port=8260 --resources='{"NPU": 8}'
```
随后，在其他节点加入主节点的集群：
```shell
# IP_ADDRESS 处填写主节点 IP 地址
ray start --address="IP_ADDRESS:6344" --resources='{"NPU": 8}'
```
最后，batch_generate_vllm_qwen25_7b.yaml文件中的num_vllm_instances参数改为8，即num_vllm_instances*infer_tensor_parallel_size==总卡数,在主节点上启动训练：
```shell
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HYDRA_FULL_ERROR=1

python cli/rejection_sampling.py --config-name "batch_generate_vllm_qwen25_7b"
```
结束之后，使用如下命令行结束 ray 进程
```shell
ray stop
```
注意：所有节点的代码、权重、数据等路径的层级要保持一致，且启动ray的时候都位于MindSpeed-RL目录下


### Step2：GenRM生成式奖励模型拒绝采样

GenRM生成式奖励模型拒绝采样需配置以下参数：

- **`--task rejection_sampling`**
  generate_vllm为批量推理阶段，rejection_sampling为奖励模型拒绝采样阶段
- **`--map-keys`**
  必选，配置字段映射来使用数据集，prompt、response字段必须，gt_answer字段可选
- **`--use-ground-truth-answer`**
  可选，使用正确答案来评估得分
- **`--model_path`**
  必选，LLM模型的路径，模型为hf格式
- **`--dataset_path`**
  必选，数据集路径，即step1输出的路径
- **`--output-path`**
  必选，结果保存路径。 保存为json格式，有prompt,output,reward三个字段。
- **`--save_rm_judgement`**
  可选，是否保存中间过程中奖励模型的判别评语。
- **`--rm_judgement_path`**
  可选，判别评语的保存路径，如果save_rm_judgement设置为true，则保存到此路径。
- **`num_vllm_instances`**
  可选，num_vllm_instances实例数目，默认为1

除上述参数外，还需配置vllm推理参数，与Step1的vllm批量推理中的vllm推理参数一致。


RM需保证评分效果，所以采用强模型。这里以qwen2.5-32B-Instruct模型为例。
rejection_sampling_qwen25_32b.yaml文件配置如下，其中模型输入为hf格式，输入数据为step1的输出结果，8卡启动4个实例，每个实例占2卡，开tp=2。  
```yaml
rj_config:
  task: rejection_sampling
  model_path: /model_from_hf/Qwen2.5-32B-Instruct
  dataset_path: generate_output.jsonl
  output_path: rejection_sampling_output.jsonl
  rm_judgement_path: rm_judgement.jsonl
  save_rm_judgement: True
  map_keys: '{"prompt":"prompt", "gt_answer":"gt_answer", "response":"response"}'
  use_ground_truth_answer: True
  num_vllm_instances: 4

  sampling_config:
    infer_tensor_parallel_size: 2
    max_new_tokens: 512
    max_num_seqs: 64
    temperature: 0.5
    repetition_penalty: 1.0
    top_p: 0.3
    top_k: 5
    seed: 1234
```
```shell
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HYDRA_FULL_ERROR=1

python cli/rejection_sampling.py --config-name "batch_generate_vllm_qwen25_32b"
```
多机启动方式与上一节一致。


### 例子

#### 输入数据：

**`prompt`**
```
<|im_start|>system\nA conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer><|im_end|>\n<|im_start|>user\nPlease reason step by step, and put your final answer within \\boxed{}. Find the greatest common divisor of $10293$ and $29384$.<|im_end|>\n<|im_start|>assistant
```
**`gt_answer`**
```
1
```
#### step1 推理结果(N=2, 两条)：

**`response_1`**
```
<think>First, we have $29384 = 2 \\times 10293 + 8788$, $10293 = 1 \\times 8788 + 1505$, $8788 = 5 \\times 1505 + 1223$, $1505 = 1 \\times 1223 + 282$, $1223 = 4 \\times 282 + 95$, $282 = 3 \\times 95 + 2$, $95 = 47 \\times 2 + 1$. Therefore, the greatest common divisor of $10293$ and $29384$ is $\\boxed{1}$.</think>\n<answer>\\box{1}<answer><|im_end|>
```
**`response_2`**
```
<think>**Analysis**\n\nThis problem tests the concept of the greatest common divisor.\n\nThe greatest common divisor of two positive integers is the largest integer that divides both numbers without leaving a remainder.\n\n**Solution**\n\nGiven: $10293 = 29384 \\times 3 + 705$,\n\n$29384 = 705 \\times 41 + 329$,\n\n$705 = 329 \\times 2 + 47$,\n\n$329 = 47 \\times 7$,\n\nTherefore, the greatest common divisor of $10293$ and $29384$ is $47$.\n\nHence, the answer is $\\boxed{47}$.</think>\n<answer>\\box{47}<answer><|im_end|>"
```
#### step2 RM判别结果：
**`对response_1的judgement`**
```
"judgement": " 回复结果正确，使用了辗转相除法（欧几里得算法）逐步求解两个数的最大公约数。语言表达清晰，格式正确，推理过程合理，没有重复冗余。因此，可以给出满分。\n\n<score>1.0</score>", "reward": 1.0}
```
**`对response_2的judgement`**
```
"judgement": " 回复中存在错误，计算过程有误，最终答案也不正确。根据欧几里得算法，正确的计算过程应该是：\n\n1. $29384 = 10293 \\times 2 + 8798$\n2. $10293 = 8798 \\times 1 + 1495$\n3. $8798 = 1495 \\times 6 + 1028$\n4. $1495 = 1028 \\times 1 + 467$\n5. $1028 = 467 \\times 2 + 8$\n6. $467 = 8 \\times 58 + 3$\n7. $8 = 3 \\times 2 + 2$\n8. $3 = 2 \\times 1 + 1$\n9. $2 = 1 \\times 2 + 0$\n\n所以，$10293$和$29384$的最大公约数是$1$。\n\n因此，最终答案是$\\boxed{1}$。\n\n<score>0.3</score>", "reward": 0.3}
```
回答一正确，回答二错误，奖励模型判断正确，并且分别给出了1.0和0.3的分数。

#### step2 拒绝采样最终保存结果：
```
{"prompt": "<|im_start|>system\nA conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer><|im_end|>\n<|im_start|>user\nPlease reason step by step, and put your final answer within \\boxed{}. Find the greatest common divisor of $10293$ and $29384$.<|im_end|>\n<|im_start|>assistant", "response": "<think>First, we have $29384 = 2 \\times 10293 + 8788$, $10293 = 1 \\times 8788 + 1505$, $8788 = 5 \\times 1505 + 1223$, $1505 = 1 \\times 1223 + 282$, $1223 = 4 \\times 282 + 95$, $282 = 3 \\times 95 + 2$, $95 = 47 \\times 2 + 1$. Therefore, the greatest common divisor of $10293$ and $29384$ is $\\boxed{1}$.</think>\n<answer>\\box{1}<answer><|im_end|>", "reward": 1.0}
```


## 参考文献

- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)