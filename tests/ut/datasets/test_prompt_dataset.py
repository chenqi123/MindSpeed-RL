# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import numpy as np

from mindspeed_rl.datasets.prompt_dataset import PromptDataset
from mindspeed_rl.datasets.dataloader import PromptDataLoader
from mindspeed_rl.utils.tokenizer import get_tokenizer

from tests.test_tools.dist_test import DistributedTest
from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig

import json
import re
from mindspeed_rl.utils.code_eval_toolkit import InterpreterFactory
from mindspeed_rl.models.rule_verifier import verifier

code_response = """
```python
n = int(input())
a = list(map(int, input().split()))
total = sum(a)
parity = total % 2
count = 0
for num in a:
    if num % 2 == parity:
        count += 1
print(count)
```
"""


class TestPromptDataset(DistributedTest):
    world_size = 1

    def test_prompt_dataset(self):
        tokenizer_directory = '/home/yuqi-rl/weights/qwen25-7b'
        packed_data_prefix = '/home/yuqi-rl/dataset/101k/data'
        hf_tokenizer = get_tokenizer(tokenizer_directory)
        dummy_config = MegatronConfig({}, {})
        dummy_config.stage = "ray_ppo"
        dummy_config.full_shuffle_instruction_dataset = False
        dummy_config.no_shuffle = True
        dummy_config.global_batch_size = 10
        dummy_config.dataset_additional_keys.append('tasks')
        dummy_config.dataset_additional_keys.append('labels')
        documents = np.arange(start=0, stop=10, step=1, dtype=np.int32)
        dataset = PromptDataset(
            data_prefix=packed_data_prefix,
            is_packed_data=True,
            tokenizer=hf_tokenizer,
            seq_length=1024,
            num_samples=100,
            documents=documents,
            extra_param=dummy_config,
        )
        dataloader = PromptDataLoader(dataset, 0, dummy_config.global_batch_size,
                                      dummy_config.num_workers, dummy_config.seed,
                                      dummy_config.dataset_additional_keys)

        responses = ["<think>1</think> <answer></answer>"] * 10
        responses[4] = code_response
        responses[5] = code_response
        responses[9] = code_response

        rl_config = RLConfig({})
        rl_config.verifier_function = {'math': ['format'], 'code': ['code']}
        rl_config.verifier_weight = {'math': [1], 'code': [1]}

        for item in dataloader:
            extra_data = {}
            labels = hf_tokenizer.tokenizer.batch_decode(item['labels'])
            # 是否与数学对齐
            tasks = hf_tokenizer.tokenizer.batch_decode(item['tasks'])
            extra_data['tasks'] = tasks
            extra_data['labels'] = labels
            verifier(responses, extra_data, rl_config)
            pass
