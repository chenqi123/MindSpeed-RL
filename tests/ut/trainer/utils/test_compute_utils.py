# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

from unittest.mock import Mock, patch
import pytest
import torch
import numpy as np


from mindspeed_rl.trainer.utils.compute_utils import (
    AdaptiveKLController,
    FixedKLController,
    compute_gae_advantage_return,
    compute_group_norm_advantage_return,
    get_last_reward,
)

from tests.test_tools.dist_test import DistributedTest


class TestComputeUtils(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_adaptive_kl_controller(self):
        # Test initialization
        kl_ctrl = AdaptiveKLController(init_kl_coef=0.2, target_kl=0.1, horizon=10000)
        assert kl_ctrl.value == 0.2
        assert kl_ctrl.target == 0.1
        assert kl_ctrl.horizon == 10000
        
        # Test update with current KL below target
        kl_ctrl.update(current_kl=0.05, n_steps=100)
        assert kl_ctrl.value < 0.2  # Should decrease
        
        # Test update with current KL above target
        kl_ctrl = AdaptiveKLController(init_kl_coef=0.2, target_kl=0.1, horizon=10000)
        kl_ctrl.update(current_kl=0.15, n_steps=100)
        assert kl_ctrl.value > 0.2  # Should increase

    def test_fixed_kl_controller(self):
        # Test initialization
        kl_ctrl = FixedKLController(init_kl_coef=0.2)
        assert kl_ctrl.value == 0.2
        
        # Test update (should not change value)
        kl_ctrl.update(current_kl=0.1, n_steps=100)
        assert kl_ctrl.value == 0.2

    def test_compute_gae_advantage_return(self):
        # Test with simple inputs
        token_level_rewards = torch.tensor([[1.0, 0.5, 0.2]], dtype=torch.float32)
        values = torch.tensor([[0.8, 0.6, 0.3]], dtype=torch.float32)
        eos_mask = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)
        gamma = 0.99
        lam = 0.95
        
        advantages, returns = compute_gae_advantage_return(
            token_level_rewards, values, eos_mask, gamma, lam
        )
        
        # Check shapes
        assert advantages.shape == token_level_rewards.shape
        assert returns.shape == token_level_rewards.shape
        
        # Check that advantages are whitened (mean close to 0)
        assert torch.abs(torch.mean(advantages)) < 1e-6

    def test_get_last_reward(self):
        # Test with simple inputs
        rm_scores = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        n_sample_batch = 2
        
        last_reward = get_last_reward(rm_scores, n_sample_batch)
        
        # Check shape
        assert last_reward.shape == rm_scores.shape
        
        # Check that rewards are normalized
        reshaped = last_reward.reshape(-1, n_sample_batch)
        assert torch.all(torch.abs(torch.mean(reshaped, dim=1)) < 1e-6)
        assert torch.all(torch.abs(torch.std(reshaped, dim=1) - 1.0) < 1e-6)
