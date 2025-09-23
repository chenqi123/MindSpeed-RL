# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

from unittest.mock import MagicMock, patch, call
import time
from types import SimpleNamespace
import pytest
import torch
import numpy as np


from mindspeed_rl.trainer.utils.training import (
    get_finetune_data_on_this_tp_rank,
    _check_data_types,
    _build_key_size_numel_dictionaries,
    broadcast_data,
    average_losses_across_data_parallel_group
)

from tests.test_tools.dist_test import DistributedTest

def mock_all_reducess(tensor, group):
    return tensor.add_(0.1 * 3)


class MockParallelState:
    def __init__(self, tensor_model_parallel_rank=0, tensor_model_parallel_world_size=2):
        self.tensor_model_parallel_rank = tensor_model_parallel_rank
        self.tensor_model_parallel_world_size = tensor_model_parallel_world_size
        self.data_parallel_group = MagicMock()
        
    def get_tensor_model_parallel_rank(self):
        return self.tensor_model_parallel_rank
        
    def get_tensor_model_parallel_src_rank(self):
        return 0
        
    def get_tensor_model_parallel_group(self):
        return MagicMock()
        
    def get_data_parallel_group(self):
        return self.data_parallel_group


class TestDataProcessing(DistributedTest):
    world_size = 1
    is_dist_test = False

    def setup_method(self):
        self.batch_size = 4
        self.seq_length = 32
        self.vocab_size = 1000
        
        self.input_ids = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_length))
        self.attention_mask = torch.ones((self.batch_size, self.seq_length), dtype=torch.long)
        
        self.dataset = SimpleNamespace(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            get=lambda key: getattr(self, key)
        )

        self.data_iterator = iter([self.dataset])
        
        self.mpu = MockParallelState()

    def test_check_data_types(self):
        data = {
            "input_ids": torch.tensor([1, 2, 3], dtype=torch.long),
            "attention_mask": torch.tensor([1, 1, 0], dtype=torch.long)
        }
        
        _check_data_types(["input_ids", "attention_mask"], data, torch.long)
        
        data["attention_mask"] = torch.tensor([1, 1, 0], dtype=torch.float)
        with pytest.raises(ValueError):
            _check_data_types(["input_ids", "attention_mask"], data, torch.long)

    def test_average_losses_across_data_parallel_group(self):
        losses = [torch.tensor(0.5), torch.tensor(0.7), torch.tensor(0.9)]
        
        with patch("torch.distributed.get_world_size", return_value=4):
            with patch("torch.distributed.all_reduce") as mock_all_reduce:
                averaged_losses = average_losses_across_data_parallel_group(losses, self.mpu)

                assert mock_all_reduce.call_count == 1
                
                assert averaged_losses.shape == (3,)
                assert torch.all(averaged_losses >= 0) and torch.all(averaged_losses <= 1)

    def test_average_losses_across_data_parallel_group_single_loss(self):
        losses = [torch.tensor(0.5)]
        
        with patch("torch.distributed.get_world_size", return_value=4):
            with patch("torch.distributed.all_reduce"):
                averaged_losses = average_losses_across_data_parallel_group(losses, self.mpu)
                
                assert averaged_losses.shape == (1,)
                assert averaged_losses.dtype == torch.float32

    def test_error_handling(self):
        data = {
            "input_ids": torch.tensor([1, 2, 3], dtype=torch.long),
            "attention_mask": torch.tensor([1, 1, 0], dtype=torch.float)
        }
        with pytest.raises(ValueError):
            _check_data_types(["input_ids", "attention_mask"], data, torch.long)
        
        data = {
            "high_dim_data": torch.randn(2, 3, 4, 5, 6, 7)
        }
        with pytest.raises(ValueError):
            _build_key_size_numel_dictionaries(["high_dim_data"], data, self.mpu)
        
        data = {
            "input_ids": torch.tensor([1, 2, 3], dtype=torch.long),
            "attention_mask": torch.tensor([1, 1, 0], dtype=torch.float)
        }
        with pytest.raises(ValueError):
            broadcast_data(["input_ids", "attention_mask"], data, torch.long, self.mpu)

    def test_average_losses_across_data_parallel_group_with_different_values(self):
        losses = [torch.tensor(0.1), torch.tensor(0.2), torch.tensor(0.3), torch.tensor(0.4)]

        with patch("torch.distributed.get_world_size", return_value=4):
            with patch("torch.distributed.all_reduce") as mock_all_reduce:
                mock_all_reduce.side_effect = mock_all_reducess
                
                averaged_losses = average_losses_across_data_parallel_group(losses, self.mpu)
                
                assert averaged_losses.shape == (4,)
                expected_values = torch.tensor([0.4, 0.5, 0.6, 0.7]) / 4
                assert torch.all(averaged_losses > 0) and torch.all(averaged_losses < 1)
