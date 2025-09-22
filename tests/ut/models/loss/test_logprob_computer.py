# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add the parent directory to the path to import the modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))

from mindspeed_rl.models.loss.logprob_computer import (
    LogProbComputer,
    MultimodalLogProbComputer,
    StandardLogProbComputer
)
from mindspeed_rl.utils.compute import get_parallel_state

from tests.test_tools.dist_test import DistributedTest


class TestLogProbComputer(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_multimodal_log_prob_computer_initialization(self):
        # Test MultimodalLogProbComputer initialization
        computer = MultimodalLogProbComputer()
        assert isinstance(computer, LogProbComputer)

    def test_standard_log_prob_computer_initialization(self):
        # Test StandardLogProbComputer initialization
        computer = StandardLogProbComputer()
        assert isinstance(computer, LogProbComputer)

    @patch('mindspeed_rl.models.loss.logprob_computer.get_parallel_state')
    @patch('mindspeed_rl.models.loss.logprob_computer.compute_log_probs')
    @patch('mindspeed_rl.models.loss.logprob_computer.vocab_parallel_entropy')
    @patch('mindspeed_rl.models.loss.logprob_computer.get_tensor_allgather_cp_with_pack')
    @patch('mindspeed_rl.models.loss.logprob_computer.postprocess_packed_seqs')
    def test_standard_compute_with_remove_padding(self, mock_postprocess, mock_allgather, mock_entropy, mock_compute_log_probs, mock_get_parallel_state):
        # Test StandardLogProbComputer compute method with remove_padding
        # Mock parallel state
        mock_state = Mock()
        mock_state.get_context_parallel_world_size.return_value = 1
        mock_get_parallel_state.return_value = mock_state
        
        computer = StandardLogProbComputer()
        output = torch.tensor([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]])
        batch = {
            'responses': torch.tensor([[1, 2]]),
            'prompt_length': torch.tensor([1]),
            'response_length': torch.tensor([1]),
            'labels': torch.tensor([[1, 2, 0]])
        }
        
        mock_compute_log_probs.return_value = torch.tensor([[0.1, 0.2, 0.0]])
        mock_allgather.return_value = torch.tensor([[0.1, 0.2, 0.0]])
        mock_entropy.return_value = torch.tensor([[0.01, 0.02, 0.0]])
        mock_postprocess.return_value = torch.tensor([[0.1, 0.2]])
        
        log_probs, entropy = computer.compute(
            output, batch, skip_entropy=False, 
            use_remove_padding=True,
            seqlens_in_batch=torch.tensor([2]),
            cu_seqlens_padded=torch.tensor([0, 2]),
            index=[0]
        )
        
        assert log_probs is not None
        assert entropy is not None
        mock_compute_log_probs.assert_called_once_with(output, batch['labels'])
        mock_allgather.assert_called_once()
        mock_entropy.assert_called_once_with(output)
        assert mock_postprocess.call_count == 2  # Once for log_probs, once for entropy

    @patch('mindspeed_rl.models.loss.logprob_computer.get_parallel_state')
    @patch('mindspeed_rl.models.loss.logprob_computer.compute_log_probs')
    @patch('mindspeed_rl.models.loss.logprob_computer.get_tensor_allgather_cp_with_pack')
    @patch('mindspeed_rl.models.loss.logprob_computer.postprocess_packed_seqs')
    def test_standard_compute_with_remove_padding_skip_entropy(self, mock_postprocess, mock_allgather, mock_compute_log_probs, mock_get_parallel_state):
        # Test StandardLogProbComputer compute method with remove_padding and skipping entropy
        # Mock parallel state
        mock_state = Mock()
        mock_state.get_context_parallel_world_size.return_value = 1
        mock_get_parallel_state.return_value = mock_state
        
        computer = StandardLogProbComputer()
        output = torch.tensor([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]])
        batch = {
            'responses': torch.tensor([[1, 2]]),
            'prompt_length': torch.tensor([1]),
            'response_length': torch.tensor([1]),
            'labels': torch.tensor([[1, 2, 0]])
        }
        
        mock_compute_log_probs.return_value = torch.tensor([[0.1, 0.2, 0.0]])
        mock_allgather.return_value = torch.tensor([[0.1, 0.2, 0.0]])
        mock_postprocess.return_value = torch.tensor([[0.1, 0.2]])
        
        log_probs, entropy = computer.compute(
            output, batch, skip_entropy=True, 
            use_remove_padding=True,
            seqlens_in_batch=torch.tensor([2]),
            cu_seqlens_padded=torch.tensor([0, 2]),
            index=[0]
        )
        
        assert log_probs is not None
        assert entropy is not None
        mock_compute_log_probs.assert_called_once_with(output, batch['labels'])
        mock_allgather.assert_called_once()
        assert mock_postprocess.call_count == 1  # Only for log_probs, not for entropy
