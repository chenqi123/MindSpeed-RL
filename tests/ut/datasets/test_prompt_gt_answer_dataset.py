# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import numpy as np
from datasets import Dataset

from mindspeed_rl.datasets.infer_dataset import PromptGtAnswerDataset
from mindspeed_rl.utils.tokenizer import get_tokenizer

from tests.test_tools.dist_test import DistributedTest


class TestPromptGtAnswerDataset(DistributedTest):
    world_size = 1

    def test_prompt_gt_answer_dataset(self):
        tokenizer_directory = '/data/models/llama2-7b'
        hf_tokenizer = get_tokenizer(tokenizer_directory)
        map_keys = {"prompt": "input", "gt_answer": "gt_answer"}
        input_data = Dataset.from_dict({"input": ["AAA", "BBB"], "gt_answer": ["A", "B"]})

        dataset = PromptGtAnswerDataset(
            dataset=input_data,
            tokenizer=hf_tokenizer,
            map_keys=map_keys,
            apply_chat_template=False,
            input_template=None,
        )
        assert len(dataset) == 2, "The __len__ method of the PromptGtAnswerDataset failed!"

        assert dataset[0]["prompt"] == "AAA", "The __get_item__ method of the PromptGtAnswerDataset failed!"
        assert dataset[0]["gt_answer"] == "A", "The __get_item__ method of the PromptGtAnswerDataset failed!"
        assert dataset[1]["prompt"] == "BBB", "The __get_item__ method of the PromptGtAnswerDataset failed!"
        assert dataset[1]["gt_answer"] == "B", "The __get_item__ method of the PromptGtAnswerDataset failed!"


    def test_input_template(self):
        tokenizer_directory = '/data/models/llama2-7b'
        hf_tokenizer = get_tokenizer(tokenizer_directory)
        map_keys = {"prompt": "input", "gt_answer": "gt_answer"}
        input_data = Dataset.from_dict({"input": ["AAA", "BBB"], "gt_answer": ["A", "B"]})
        input_template = "<|im_start|>You are a helpful assitant.<|im_end|>User:{} Assitant:"
        dataset = PromptGtAnswerDataset(
            dataset=input_data,
            tokenizer=hf_tokenizer,
            map_keys=map_keys,
            apply_chat_template=False,
            input_template=input_template,
        )
        assert len(dataset) == 2, "The __len__ method of the PromptGtAnswerDataset failed!"
        assert dataset[0]["prompt"] == "<|im_start|>You are a helpful assitant.<|im_end|>User:AAA Assitant:", \
            "The __get_item__ method of the PromptGtAnswerDataset failed!"
        assert dataset[0]["gt_answer"] == "A", "The __get_item__ method of the PromptGtAnswerDataset failed!"
        assert dataset[1]["prompt"] == "<|im_start|>You are a helpful assitant.<|im_end|>User:BBB Assitant:", \
            "The __get_item__ method of the PromptGtAnswerDataset failed!"
        assert dataset[1]["gt_answer"] == "B", "The __get_item__ method of the PromptGtAnswerDataset failed!"
