# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch

from mindspeed_rl.utils.context_parallel import (
    get_batch_on_this_cp_rank,
    _get_batch_on_this_cp_rank_in_megatron_cp_eod_padding,
    _get_batch_on_this_cp_rank_in_megatron_cp,
    _get_batch_on_this_cp_rank_in_ulysses_cp,
    get_ring_degree,
    allgather_tensor_cp_group,
    get_tensor_allgather_cp_with_pack,
    get_tensor_allgather_cp_without_pack
)

from tests.test_tools.dist_test import DistributedTest


class MockParallelState:
    def __init__(self, cp_rank=0, cp_size=1):
        self.cp_rank = cp_rank
        self.cp_size = cp_size
        
    def get_context_parallel_rank(self):
        return self.cp_rank
        
    def get_context_parallel_world_size(self):
        return self.cp_size
        
    def get_context_parallel_group(self):
        return Mock()


class TestContextParallel(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_get_ring_degree(self):
        # Mock megatron config
        class MockMegatronConfig:
            def __init__(self, cp_size=1, algo='megatron_cp_algo', ulysses_degree=2):
                self.context_parallel_size = cp_size
                self.context_parallel_algo = algo
                self.ulysses_degree_in_cp = ulysses_degree
                
        # Test with context_parallel_size = 1
        config = MockMegatronConfig(cp_size=1)
        assert get_ring_degree(config) == 1
        
        # Test with megatron_cp_algo
        config = MockMegatronConfig(cp_size=4, algo='megatron_cp_algo')
        assert get_ring_degree(config) == 4
        
        # Test with ulysses_cp_algo
        config = MockMegatronConfig(cp_size=4, algo='ulysses_cp_algo')
        assert get_ring_degree(config) == 1
        
        # Test with invalid ulysses degree
        config = MockMegatronConfig(cp_size=5, algo='other_algo', ulysses_degree=2)
        with pytest.raises(ValueError):
            get_ring_degree(config)
        
    @patch('mindspeed_rl.utils.context_parallel.get_parallel_state')
    def test_get_batch_on_this_cp_rank_megatron_cp(self, mock_get_parallel_state):
        # Mock parallel state
        mock_parallel_state = MockParallelState(cp_rank=0, cp_size=2)
        mock_get_parallel_state.return_value = mock_parallel_state
        
        # Mock megatron config
        class MockMegatronConfig:
            context_parallel_size = 2
            context_parallel_algo = 'megatron_cp_algo'
            reset_attention_mask = False
            attention_mask_type = 'causal'
            
        config = MockMegatronConfig()
        batch = {'input_ids': torch.arange(32).reshape(2, 16)}
        
        result, index = get_batch_on_this_cp_rank(config, batch, [16])
        
        # Should split the sequence dimension
        assert result['input_ids'].shape[1] == 16 // (2 * 2) * 2
        assert index is not None

    @patch('mindspeed_rl.utils.context_parallel.get_parallel_state')
    def test_get_batch_on_this_cp_rank_ulysses_cp(self, mock_get_parallel_state):
        # Mock parallel state
        mock_parallel_state = MockParallelState(cp_rank=0, cp_size=2)
        mock_get_parallel_state.return_value = mock_parallel_state
        
        # Mock megatron config
        class MockMegatronConfig:
            context_parallel_size = 2
            context_parallel_algo = 'ulysses_cp_algo'
            
        config = MockMegatronConfig()
        batch = {'input_ids': torch.arange(32).reshape(2, 16)}
        
        result, _ = get_batch_on_this_cp_rank(config, batch, [16])
        
        # Should split the sequence dimension
        assert result['input_ids'].shape[1] == 16 // 2

    @patch('mindspeed_rl.utils.context_parallel.get_parallel_state')
    def test_get_tensor_allgather_cp_without_pack(self, mock_get_parallel_state):
        # Mock parallel state
        mock_parallel_state = MockParallelState(cp_rank=0, cp_size=2)
        mock_get_parallel_state.return_value = mock_parallel_state
        
        # Mock allgather_tensor_cp_group
        with patch('mindspeed_rl.utils.context_parallel.allgather_tensor_cp_group') as mock_allgather:
            # Set up mock
            mock_allgather.return_value = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
            
            cp_tensor = torch.tensor([[1, 2]])
            index = torch.tensor([0, 1])
            
            result = get_tensor_allgather_cp_without_pack(cp_tensor, 2, index)
            
            # Should restore order based on index
            expected = torch.tensor([[1, 3, 4, 2], [5, 7, 8, 6]])  # Simplified expected
            assert torch.equal(result, expected)
