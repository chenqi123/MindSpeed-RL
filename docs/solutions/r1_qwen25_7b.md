# DeepSeek-R1-Qwen25-7B
R1模型是使用base模型，通过SFT进行让模型学习到GPRO+规则奖励打分进行训练，本篇工作使用Qwen25-7B模型复现DeepSeek-R1，使用单机A2，其中grpo耗时约11.2h。

## 整体流程示意图
R1模型包含冷启动、强化学习、SFT与混合奖励强化学习4步，为了验证功能我们进行了SFT与混合奖励强化学习，在评测集上看到了一定提升。
![模型奖励](../../sources/images/r1/R1_roadmap.png)


## 复现效果
### SFT训练细节
我们使用Qwen-2.5-7B base模型在[openR1-math-220k](https://www.modelscope.cn/datasets/open-r1/OpenR1-Math-220k/files)数据集和firefly-cot上微调，两个数据集以3：1的比例混合。
firefly-cot数据集基于[firefly数据集](https://www.modelscope.cn/datasets/YeungNLP/firefly-pretrain-dataset)在Qwen-2.5-72B instruction模型上生成思维链并进行拼接，生成时所用prompt如下，其中input_text和target_text为firefly数据集中的input和target列：
    
```python
system = f"""<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"""
bot = f"""<|im_end|>\n<|im_start|>assistant"""
prompt = f"""任务目标：根据给定的 **问题**（Prompt）和 **答案**（Answer），生成一个Chain of Thought (CoT)。CoT 应该清楚地展示从问题到答案的推理过程，详细描述思维链的每个步骤，帮助解释如何得出最终答案。 \
    格式说明：1. 问题（Prompt）：给定的问题是一个开放性的问题，通常涉及推理、分析或理解。 2. 答案（Answer）：给定的答案是模型的预期输出。你需要根据这个答案生成推理链，但在此时理论上不应直接使用答案来构建思维链。 \
    3. Chain of Thought (CoT)：你需要生成一个逐步推理的过程，详细描述如何从问题出发，经过一系列思考和推理，最终得出答案。每一步应该解释为什么要做出某个推论，以及每个推理环节背后的逻辑基础。 \
    具体要求：第一步：从问题本身开始分析，识别问题中的关键信息和背景。第二步：逐步展开推理过程，考虑到相关的知识、背景、假设和逻辑。第三步：逐步细化每个推理环节，确保每一步清楚地连接到下一步，最终得出答案。 \
    第四步：在每个推理环节中解释背后的思维过程，使其对读者（或模型）透明易懂。 **问题**：{input_text} **答案**：{target_text}"""
full_input = system + prompt + bot
```


| 迭代  |  最大学习率  | 最小学习率 |    衰减    | gbs |
|:---:|:-------:|:-----:|:--------:|:--------:|
| 500 | 1.25e-6 |  1.25e-7  |  cosine  |  128 |
### GRPO训练细节
我们使用Qwen-2.5-7B base模型在pe-nlp数据集和dpo_en_zh上训练，使用标准的格式奖励和准确性奖励，训练超参如下：

| 迭代 |       学习率       |  gbs  |  采样数 | 温度 |  kl-coef  | 输出长度 |        规则奖励        |
|:--:|:---------------:|:----:|:----:|:----:|:---------:|:----:|:------------------:|
| 50 | 5e-7 (constant) |  64  |  8  |  0.8  |  0.0001   |  2048  | base_acc_wo_format |

**训练过程reward model奖励与数学答案准确率变化：**

![模型奖励](../../sources/images/r1/tb_R1_7b_score_mean.png)
![数学答案准确率](../../sources/images/r1/tb_R1_7b_base_acc_mean.png)

### 评测结果
|        Model         | MATH 500 (Pass@1) | AIME24  (Avg@32) | GPQA Diamond(Pass@1) |
|:--------------------:|:-----------------:|:----------------:|:--------------------:|
|     Qwen-2.5-7B      |       54.4        |       6.6        |        21.21         |
|   Qwen-2.5-7B+SFT    |       70.4        |       7.5        |        32.32         |
| Qwen-2.5-7B+SFT+GRPO |     **73.2**      |     **11.3**     |      **33.84**       |



## 环境配置
配置MindSpeed-RL基础环境以及准备代码，参考[安装指南](../install_guide.md)

## 模型选择
* 基座模型：Qwen2.5-7B [[**下载**]](https://huggingface.co/Qwen/Qwen2.5-7B)
* 奖励模型：奖励模型采用内部训练的输出奖励模型，在输入数据的eos token处输出奖励。

### 权重转换
在进行RL训练之前，模型需要从HuggingFace权重转换为megatron权重，可参考[**权重转换部分**](../algorithms/grpo.md)，


```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 设置需要的权重转换参数

# actor使用TP4PP1，将脚本里改成TP4PP1配置
# reference使用TP1PP1，将脚本里改成TP1PP1配置
bash examples/ckpt/ckpt_convert_qwen25_hf2mcore.sh

# 训练完后如需要转回HF格式
bash examples/ckpt/ckpt_convert_qwen25_mcore2hf.sh
```

## 数据集
在SFT中我们使用了如下数据集：
* [openr1 math 220k](https://www.modelscope.cn/datasets/open-r1/OpenR1-Math-220k/files)，进行可如下拼接：
```python
import pandas
output_file = "./concatted.parquet"
dfs = [pandas.read_parquet('./open_r1_math.parquet')]
df = pandas.concat(dfs)
reannotated_assistant_content, problem = [], []
for i, c, o, a in zip(df['problem'], df['solution'], df['answer'], df['correctness_count']):
    if a == 2:
        problem.append(i)
        reannotated_assistant_content.append('<think>'+ c + '''</think>\n<answer>\\\\box{''' + o + '''}</answer>''')      
pandas.DataFrame.from_dict({'instruction':problem, 'output':reannotated_assistant_content}).to_parquet(output_file)
```
* firefly-cot数据集基于[firefly数据集](https://www.modelscope.cn/datasets/YeungNLP/firefly-pretrain-dataset)在Qwen-2.5-72B instruction模型上生成思维链并进行拼接

在GRPO中我们使用了如下数据集：
* pe-nlp数据集用于提供GRPO数学奖励[pe-nlp](https://huggingface.co/datasets/pe-nlp/math_level3to5_data_processed_with_qwen_prompt)
* [DPO-En-Zh-20k](https://www.modelscope.cn/datasets/baierfa/DPO-En-Zh-20k/summary)数据集，使用如下代码提取prompt：
```python
import json
data=json.load(open('./dpo_en.json'))
for sample in data:
    sample['conversations'].append({'from': 'gpt', 'value': 'dummy'})
json_data = json.dumps(data)
with open('dpo_en_prompt.json', 'w') as f:
    f.write(json_data)
```
### 数据预处理
在预处理前，需要自行准备上述数据集。在configs/datasets/r1_zero_qwen25_7b.yaml的基础上分别进行如下修改：

|                数据集                 |           data-handler            | map-keys |   prompt-type   |
|:----------------------------------:|:---------------------------------:|:--------:|:---------------:|
|          openr1 math 220k          |   AlpacaStyleInstructionHandler   |    -     |     qwen_r1     |
|          firefly-cot           |  AlpacaStyleInstructionHandler  |    -     | qwen_r1_general |
|          pe-nlp           |  R1AlpacaStyleInstructionHandler  |   {"prompt":"problem", "query":"", "response": "answer", "system":""}    |     qwen_r1     |
|          DPO-En-Zh-20k           | R1SharegptStyleInstructionHandler |    -     |      qwen       |

  ```shell
  # 启动转换
  bash examples/data/preprocess_data.sh r1_zero_qwen25_7b
  ```
在sft中，通过如下设置混合数据集，示例中数据集混合比例为3：1
  ```shell
  # 数据集权重，数据集路径，数据集权重，数据集路径
  3,Qwen_tokenized/open_r1_math_sft,1,Qwen_tokenized/firefly_cot
  ```
在grpo中通过如下设置混合数据集，示例中数据集混合比例为1：1
  ```yaml
megatron_training:
  dataset_additional_keys: ['labels', 'category']
  data_path:
    -  
      path: dpo_latest/general
      weight: 1
      category: 'general'
    -  
      path: pe_nlp/pe_nlp
      weight: 1
      category: 'math'
  split: 100,0,0
  ```


## 奖励函数
由于SFT后的模型格式相对固定，已经遵循思维链的格式，也难以用格式奖励引导，因此对grpo使用base_acc_wo_format奖励函数。
本例依照DeepSeek-R1论文中的描述，使用规则-模型混合奖励混合奖励，对每个数据集指定不同的数据集类型，数据集按weight混合。

示例中通过category字段dpo数据集为类型general，pe_nlp数据集为类型math。
verifier_function下的category指定该category启用的奖励，当前支持model与rule类型，同一个样本只能有rule或model类型。
对于rule类型，所有在其上启用的奖励函数会被加权求和，权值为weight。使用这种格式的verifier时，verifier_weight参数不会起作用。
  ```yaml
megatron_training:
  dataset_additional_keys: ['labels', 'category']
  data_path:
    -  
      path: dpo_latest/general
      weight: 1
      category: 'general'
    -  
      path: pe_nlp/pe_nlp
      weight: 1
      category: 'math'
  split: 100,0,0
rl_config:
  verifier_function:
    -
      category: 'math'
      type: 'rule'
      func: "base_acc_wo_format"
      weight: 1
    -
      category: 'general'
      type: 'model'
      func: "output_reward_model"
      weight: 1
  ```


## 训练
### 配置准备
修改configs/grpo_trainer_qwen25_7b_R1和sft_qwen25_7b_R1中的路径为对应数据集与权重位置。

### 启动训练
通过如下命令启动SFT训练：

```shell
python ./cli/grain_sft.py --config-name sft_qwen25_7b_R1
```
微调后，使用qwen-7b-instruction的generation_config.json替代原有的generation_config.json.
通过如下命令启动GRPO训练：
```shell
python ./cli/grain_grpo.py --config-name grpo_trainer_qwen25_7b_R1
```
