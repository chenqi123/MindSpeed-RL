# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import os
import sys
import math
from unittest.mock import Mock, patch, MagicMock
import pytest
import torch
import numpy as np

# Add the parent directory to the path to import the modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))

from mindspeed_rl.models.loss.grpo_actor_loss_func import GRPOActorLossFunc
from mindspeed_rl.models.loss.loss_func_factory import LossFuncFactory
from mindspeed_rl.utils.utils import MsProbe

from tests.test_tools.dist_test import DistributedTest


class TestGRPOActorLossFunc(DistributedTest):
    world_size = 1
    is_dist_test = False

    def setup_method(self):
        # Create a GRPOActorLossFunc instance for testing
        self.loss_func = GRPOActorLossFunc()

    def test_grpo_actor_loss_func_initialization(self):
        # Test GRPOActorLossFunc initialization
        assert math.isclose(self.loss_func.clip_ratio, 0.2)
        assert math.isclose(self.loss_func.entropy_coeff, 0.0)
        assert hasattr(self.loss_func, 'logprob_computer')
        assert not hasattr(self.loss_func, 'kl_ctrl')  # Should be set via add_loss_meta_info
        assert not hasattr(self.loss_func, 'kl_penalty')  # Should be set via add_loss_meta_info

    def test_add_loss_meta_info(self):
        # Test add_loss_meta_info method with all parameters
        meta_info = {
            "clip_ratio": 0.3,
            "kl_ctrl": 0.1,
            "entropy_coeff": 0.01,
            "kl_penalty": "low_var_kl"
        }
        self.loss_func.add_loss_meta_info(meta_info)
        
        assert math.isclose(self.loss_func.clip_ratio, 0.3)
        assert math.isclose(self.loss_func.kl_ctrl, 0.1)
        assert math.isclose(self.loss_func.entropy_coeff, 0.01)
        assert self.loss_func.kl_penalty == "low_var_kl"

    def test_add_loss_meta_info_partial(self):
        # Test add_loss_meta_info with partial parameters
        meta_info = {
            "clip_ratio": 0.3,
            "entropy_coeff": 0.01
        }
        self.loss_func.add_loss_meta_info(meta_info)
        
        assert math.isclose(self.loss_func.clip_ratio, 0.3)
        assert math.isclose(self.loss_func.entropy_coeff, 0.01)
        # Other parameters should remain unchanged
        assert not hasattr(self.loss_func, 'kl_ctrl')
        assert not hasattr(self.loss_func, 'kl_penalty')

    def test_add_loss_meta_info_none(self):
        # Test add_loss_meta_info with None
        original_clip_ratio = self.loss_func.clip_ratio
        original_entropy_coeff = self.loss_func.entropy_coeff
        self.loss_func.add_loss_meta_info(None)
        
        assert math.isclose(self.loss_func.clip_ratio, original_clip_ratio)
        assert math.isclose(self.loss_func.entropy_coeff, original_entropy_coeff)

    def test_add_loss_meta_info_empty(self):
        # Test add_loss_meta_info with empty dict
        original_clip_ratio = self.loss_func.clip_ratio
        original_entropy_coeff = self.loss_func.entropy_coeff
        self.loss_func.add_loss_meta_info({})
        
        assert math.isclose(self.loss_func.clip_ratio, original_clip_ratio)
        assert math.isclose(self.loss_func.entropy_coeff, original_entropy_coeff)

    def test_get_policy_loss_input_valid(self):
        # Test _get_policy_loss_input with valid data
        batch = {
            'responses': torch.tensor([[1, 2, 3], [4, 5, 6]]),
            'old_log_prob': torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
            'advantages': torch.tensor([[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]]),
            'ref_log_prob': torch.tensor([[0.05, 0.06, 0.07], [0.08, 0.09, 0.1]]),
            'response_length': torch.tensor([2, 2])
        }
        
        response_mask, old_log_prob, advantages, ref_log_prob = self.loss_func._get_policy_loss_input(batch)
        
        assert response_mask is not None
        assert old_log_prob is not None
        assert advantages is not None
        assert ref_log_prob is not None
        assert response_mask.shape == (2, 3)
        assert old_log_prob.shape == (2, 3)
        assert advantages.shape == (2, 3)
        assert ref_log_prob.shape == (2, 3)

    def test_get_policy_loss_input_missing_responses(self):
        # Test _get_policy_loss_input with missing responses
        batch = {
            'old_log_prob': torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
            'advantages': torch.tensor([[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]]),
            'ref_log_prob': torch.tensor([[0.05, 0.06, 0.07], [0.08, 0.09, 0.1]]),
            'response_length': torch.tensor([2, 2])
        }
        
        with pytest.raises(ValueError, match="The responses is None"):
            self.loss_func._get_policy_loss_input(batch)

    def test_get_policy_loss_input_missing_optional(self):
        # Test _get_policy_loss_input with missing optional parameters
        batch = {
            'responses': torch.tensor([[1, 2, 3], [4, 5, 6]]),
            'response_length': torch.tensor([2, 2])
        }
        
        response_mask, old_log_prob, advantages, ref_log_prob = self.loss_func._get_policy_loss_input(batch)
        
        assert response_mask is not None
        assert old_log_prob is None
        assert advantages is None
        assert ref_log_prob is None
        assert response_mask.shape == (2, 3)

    @patch('mindspeed_rl.models.loss.grpo_actor_loss_func.compute_kl_penalty')
    def test_compute_grpo_policy_loss(self, mock_compute_kl):
        # Test _compute_grpo_policy_loss method
        old_log_prob = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        log_prob = torch.tensor([[0.15, 0.25, 0.35], [0.45, 0.55, 0.65]])
        ref_log_prob = torch.tensor([[0.12, 0.22, 0.32], [0.42, 0.52, 0.62]])
        advantages = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        entropy = torch.tensor([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]])
        eos_mask = torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=torch.float32)
        cliprange = 0.2
        kl_ctrl = Mock()
        kl_ctrl.value = 0.1
        kl_penalty = "low_var_kl"
        entropy_coeff = 0.01
        
        mock_compute_kl.return_value = torch.tensor([[0.001, 0.002, 0.0], [0.003, 0.004, 0.0]])
        
        result = self.loss_func._compute_grpo_policy_loss(
            old_log_prob, log_prob, ref_log_prob, advantages, entropy, eos_mask,
            cliprange, kl_ctrl, kl_penalty, entropy_coeff
        )
        
        assert len(result) == 5
        pg_loss, pg_clipfrac, ppo_kl, kl_loss, entropy_loss = result
        assert pg_loss is not None
        assert isinstance(pg_loss, torch.Tensor)
        assert pg_clipfrac is not None
        assert isinstance(pg_clipfrac, torch.Tensor)
        assert ppo_kl is not None
        assert isinstance(ppo_kl, torch.Tensor)
        assert kl_loss is not None
        assert isinstance(kl_loss, torch.Tensor)
        assert entropy_loss is not None
        assert isinstance(entropy_loss, torch.Tensor)
        mock_compute_kl.assert_called_once_with(log_prob, ref_log_prob, kl_penalty)

    @patch('mindspeed_rl.models.loss.grpo_actor_loss_func.compute_kl_penalty')
    def test_compute_grpo_policy_loss_no_old_log_prob(self, mock_compute_kl):
        # Test _compute_grpo_policy_loss with no old_log_prob
        old_log_prob = None
        log_prob = torch.tensor([[0.15, 0.25, 0.35], [0.45, 0.55, 0.65]])
        ref_log_prob = torch.tensor([[0.12, 0.22, 0.32], [0.42, 0.52, 0.62]])
        advantages = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        entropy = torch.tensor([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]])
        eos_mask = torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=torch.float32)
        cliprange = 0.2
        kl_ctrl = Mock()
        kl_ctrl.value = 0.1
        kl_penalty = "low_var_kl"
        entropy_coeff = 0.01
        
        mock_compute_kl.return_value = torch.tensor([[0.001, 0.002, 0.0], [0.003, 0.004, 0.0]])
        
        result = self.loss_func._compute_grpo_policy_loss(
            old_log_prob, log_prob, ref_log_prob, advantages, entropy, eos_mask,
            cliprange, kl_ctrl, kl_penalty, entropy_coeff
        )
        
        assert len(result) == 5
        pg_loss, pg_clipfrac, ppo_kl, kl_loss, entropy_loss = result
        assert pg_loss is not None
        assert isinstance(pg_loss, torch.Tensor)

    def test_loss_func_factory_instantiation(self):
        # Test that GRPOActorLossFunc can be instantiated through the factory
        loss_func = LossFuncFactory.get_instance('ray_grpo', 'actor')
        assert isinstance(loss_func, GRPOActorLossFunc)