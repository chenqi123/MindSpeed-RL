# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch

from mindspeed_rl.datasets.dataloader import (
    PromptDataLoader,
    MultiModalDataLoader,
    PairwiseDataCollatorWithPadding
)

from tests.test_tools.dist_test import DistributedTest


class TestDataLoader(DistributedTest):
    world_size = 1
    is_dist_test = False

    def create_mock_dataset(self, size=10):
        """Create a mock dataset for testing"""
        dataset = Mock()
        dataset.__len__ = Mock(return_value=size)
        return dataset

    def test_prompt_data_loader_init(self):
        dataset = self.create_mock_dataset()
        dataset_additional_keys = ["attention_mask", "labels"]
        
        dataloader = PromptDataLoader(
            dataset=dataset,
            global_batch_size=4,
            num_workers=0,
            seed=42,
            dataset_additional_keys=dataset_additional_keys,
            no_shuffle=False,
            is_pairwise_dataset=False
        )
        
        assert dataloader.batch_size == 4
        assert dataloader.num_workers == 0
        assert isinstance(dataloader.sampler, torch.utils.data.sampler.RandomSampler)
        assert dataloader.drop_last is True
        
        dataloader = PromptDataLoader(
            dataset=dataset,
            global_batch_size=4,
            num_workers=0,
            seed=42,
            dataset_additional_keys=dataset_additional_keys,
            no_shuffle=True,
            is_pairwise_dataset=False
        )
        
        assert isinstance(dataloader.sampler, torch.utils.data.sampler.SequentialSampler)

    def test_prompt_data_loader_collator(self):
        dataset = self.create_mock_dataset()
        dataset_additional_keys = ["attention_mask", "labels"]
        
        dataloader = PromptDataLoader(
            dataset=dataset,
            global_batch_size=4,
            num_workers=0,
            seed=42,
            dataset_additional_keys=dataset_additional_keys,
            no_shuffle=False,
            is_pairwise_dataset=False
        )
        
        features = [
            {
                "input_ids": [1, 2, 3, 4],
                "attention_mask": [1, 1, 1, 1],
                "labels": [1, 2, 3, 4]
            },
            {
                "input_ids": [5, 6, 7, 8],
                "attention_mask": [1, 1, 1, 1],
                "labels": [5, 6, 7, 8]
            }
        ]
        
        result = dataloader.collate_fn(features)
        
        assert "prompts" in result
        assert "attention_mask" in result
        assert "labels" in result
        assert len(result["prompts"]) == 2
        assert len(result["attention_mask"]) == 2
        assert len(result["labels"]) == 2
        assert isinstance(result["prompts"][0], torch.Tensor)
        assert isinstance(result["attention_mask"][0], torch.Tensor)
        assert isinstance(result["labels"][0], torch.Tensor)

    @patch('mindspeed_rl.datasets.dataloader.PairwiseDataCollatorWithPadding')
    def test_prompt_data_loader_pairwise(self, mock_collator):
        dataset = self.create_mock_dataset()
        dataset_additional_keys = ["attention_mask", "labels"]
        
        mock_tokenizer = Mock()
        
        dataloader = PromptDataLoader(
            dataset=dataset,
            global_batch_size=4,
            num_workers=0,
            seed=42,
            dataset_additional_keys=dataset_additional_keys,
            no_shuffle=False,
            is_pairwise_dataset=True,
            tokenizer=mock_tokenizer
        )
        
        mock_collator.assert_called_once_with(
            mock_tokenizer,
            pad_to_multiple_of=8,
            return_tensors='pt',
            padding=True
        )

    def test_multi_modal_data_loader_init(self):
        dataset = self.create_mock_dataset()
        dataset_additional_keys = ["attention_mask", "labels"]
        
        dataloader = MultiModalDataLoader(
            dataset=dataset,
            global_batch_size=4,
            num_workers=0,
            seed=42,
            dataset_additional_keys=dataset_additional_keys,
            no_shuffle=False
        )
        
        assert dataloader.batch_size == 4
        assert dataloader.num_workers == 0
        assert isinstance(dataloader.sampler, torch.utils.data.sampler.RandomSampler)
        assert dataloader.drop_last is True
        
        dataloader = MultiModalDataLoader(
            dataset=dataset,
            global_batch_size=4,
            num_workers=0,
            seed=42,
            dataset_additional_keys=dataset_additional_keys,
            no_shuffle=True
        )
        
        assert isinstance(dataloader.sampler, torch.utils.data.sampler.SequentialSampler)

    def test_multi_modal_data_loader_collate_fn(self):
        dataset = self.create_mock_dataset()
        dataset_additional_keys = ["attention_mask", "labels"]
        
        dataloader = MultiModalDataLoader(
            dataset=dataset,
            global_batch_size=4,
            num_workers=0,
            seed=42,
            dataset_additional_keys=dataset_additional_keys,
            no_shuffle=False
        )
        
        features = [
            {
                "prompts": [1, 2, 3, 4],
                "attention_mask": [1, 1, 1, 1],
                "labels": [1, 2, 3, 4]
            },
            {
                "prompts": [5, 6, 7, 8],
                "attention_mask": [1, 1, 1, 1],
                "labels": [5, 6, 7, 8]
            }
        ]
        
        result = dataloader.collate_fn(features)
        
        assert "prompts" in result
        assert "attention_mask" in result
        assert "labels" in result
        assert len(result["prompts"]) == 2
        assert len(result["attention_mask"]) == 2
        assert len(result["labels"]) == 2
        assert isinstance(result["prompts"][0], torch.Tensor)
        assert isinstance(result["attention_mask"][0], list)
        assert isinstance(result["labels"][0], list)

    def test_pairwise_data_collator_concat(self):
        concatenated_features = []
        features = [
            {
                "chosen_input_ids": [1, 2, 3],
                "chosen_attention_mask": [1, 1, 1],
                "chosen_labels": [1, 2, 3],
                "rejected_input_ids": [4, 5, 6],
                "rejected_attention_mask": [1, 1, 1],
                "rejected_labels": [4, 5, 6]
            }
        ]
        
        PairwiseDataCollatorWithPadding._concat(concatenated_features, features)
        
        assert len(concatenated_features) == 2
        assert concatenated_features[0]["input_ids"] == [1, 2, 3]
        assert concatenated_features[0]["attention_mask"] == [1, 1, 1]
        assert concatenated_features[0]["labels"] == [1, 2, 3]
        assert concatenated_features[1]["input_ids"] == [4, 5, 6]
        assert concatenated_features[1]["attention_mask"] == [1, 1, 1]
        assert concatenated_features[1]["labels"] == [4, 5, 6]
