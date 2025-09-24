# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import math
from unittest.mock import Mock, patch
import pytest
import torch
import torch.nn.functional as F


from mindspeed_rl.models.loss.ppo_actor_loss_func import PPOActorLossFunc
from tests.test_tools.dist_test import DistributedTest


class TestPPOActorLossFunc(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_initialization(self):
        self.loss_func = PPOActorLossFunc()
        self.loss_func.MsProbe = Mock()
        self.loss_func.MsProbe.save_data = Mock()
        assert math.isclose(self.loss_func.clip_ratio, 0.2)
        assert math.isclose(self.loss_func.clip_ratio, 0.0)

    def test_add_loss_meta_info(self):
        self.loss_func = PPOActorLossFunc()
        self.loss_func.MsProbe = Mock()
        self.loss_func.MsProbe.save_data = Mock()
        meta_info = {
            "clip_ratio": 0.3,
            "entropy_coeff": 0.1
        }
        self.loss_func.add_loss_meta_info(meta_info)
        
        assert math.isclose(self.loss_func.clip_ratio, 0.3)
        assert math.isclose(self.loss_func.entropy_coeff, 0.1)

    def test_get_policy_loss_input(self):
        self.loss_func = PPOActorLossFunc()
        self.loss_func.MsProbe = Mock()
        self.loss_func.MsProbe.save_data = Mock()
        batch = {
            'responses': torch.randn(2, 10),
            'response_length': torch.tensor([5, 7]),
            'old_log_prob': torch.randn(2, 10),
            'advantages': torch.randn(2, 10),
            'ref_log_prob': torch.randn(2, 10)
        }
        
        response_mask, old_log_prob, advantages, ref_log_prob = self.loss_func._get_policy_loss_input(batch)
        
        assert response_mask is not None
        assert old_log_prob is not None
        assert advantages is not None
        assert ref_log_prob is not None

    def test_get_policy_loss_input_missing_fields(self):
        self.loss_func = PPOActorLossFunc()
        self.loss_func.MsProbe = Mock()
        self.loss_func.MsProbe.save_data = Mock()
        batch = {
            'responses': torch.randn(2, 10),
            'response_length': torch.tensor([5, 7])
        }
        
        response_mask, old_log_prob, advantages, ref_log_prob = self.loss_func._get_policy_loss_input(batch)
        
        assert response_mask is not None
        assert old_log_prob is None
        assert advantages is None
        assert ref_log_prob is None

    def test_get_policy_loss_input_no_responses(self):
        self.loss_func = PPOActorLossFunc()
        self.loss_func.MsProbe = Mock()
        self.loss_func.MsProbe.save_data = Mock()
        """测试获取策略损失输入时缺少responses字段"""
        batch = {
            'response_length': torch.tensor([5, 7])
        }
        
        with pytest.raises(ValueError, match="The responses is None"):
            self.loss_func._get_policy_loss_input(batch)

    @patch('mindspeed_rl.models.loss.ppo_actor_loss_func.BaseLossFunc.compute_log_probs')
    def test_compute_loss_forward_only(self, mock_compute_log_probs):
        self.loss_func = PPOActorLossFunc()
        self.loss_func.MsProbe = Mock()
        self.loss_func.MsProbe.save_data = Mock()
        mock_log_probs = torch.randn(2, 10)
        mock_compute_log_probs.return_value = (mock_log_probs, None)
        
        output = torch.randn(2, 10, 100)
        batch = {
            'responses': torch.randint(0, 100, (2, 10)),
            'response_length': torch.tensor([5, 7])
        }
        
        result = self.loss_func.compute_loss(output, batch, forward_only=True)
        
        assert torch.equal(result, mock_log_probs)
        mock_compute_log_probs.assert_called_once()

    def test_compute_ppo_policy_loss(self):
        self.loss_func = PPOActorLossFunc()
        self.loss_func.MsProbe = Mock()
        self.loss_func.MsProbe.save_data = Mock()
        batch_size, seq_len = 2, 5
        old_log_prob = torch.randn(batch_size, seq_len)
        log_prob = torch.randn(batch_size, seq_len)
        advantages = torch.randn(batch_size, seq_len)
        eos_mask = torch.ones(batch_size, seq_len)
        entropy = torch.randn(batch_size, seq_len)
        
        pg_loss, pg_clipfrac, ppo_kl, entropy_loss = self.loss_func._compute_ppo_policy_loss(
            old_log_prob, log_prob, advantages, eos_mask, self.loss_func.clip_ratio, entropy, self.loss_func.entropy_coeff
        )
        
        assert isinstance(pg_loss, torch.Tensor)
        assert pg_loss.dim() == 0
        assert isinstance(pg_clipfrac, torch.Tensor)
        assert pg_clipfrac.dim() == 0
        assert isinstance(ppo_kl, torch.Tensor)
        assert ppo_kl.dim() == 0
        assert isinstance(entropy_loss, torch.Tensor)
        assert entropy_loss.dim() == 0

    def test_compute_ppo_policy_loss_no_old_log_prob(self):
        self.loss_func = PPOActorLossFunc()
        self.loss_func.MsProbe = Mock()
        self.loss_func.MsProbe.save_data = Mock()
        batch_size, seq_len = 2, 5
        log_prob = torch.randn(batch_size, seq_len)
        advantages = torch.randn(batch_size, seq_len)
        eos_mask = torch.ones(batch_size, seq_len)
        entropy = torch.randn(batch_size, seq_len)
        
        pg_loss, pg_clipfrac, ppo_kl, entropy_loss = self.loss_func._compute_ppo_policy_loss(
            None, log_prob, advantages, eos_mask, self.loss_func.clip_ratio, entropy, self.loss_func.entropy_coeff
        )
        
        assert isinstance(pg_loss, torch.Tensor)
        assert pg_loss.dim() == 0

    def test_compute_ppo_policy_loss_zero_entropy_coeff(self):
        self.loss_func = PPOActorLossFunc()
        self.loss_func.MsProbe = Mock()
        self.loss_func.MsProbe.save_data = Mock()
        batch_size, seq_len = 2, 5
        old_log_prob = torch.randn(batch_size, seq_len)
        log_prob = torch.randn(batch_size, seq_len)
        advantages = torch.randn(batch_size, seq_len)
        eos_mask = torch.ones(batch_size, seq_len)
        entropy = torch.randn(batch_size, seq_len)
        
        pg_loss, pg_clipfrac, ppo_kl, entropy_loss = self.loss_func._compute_ppo_policy_loss(
            old_log_prob, log_prob, advantages, eos_mask, self.loss_func.clip_ratio, entropy, 0.0
        )
        
        assert isinstance(pg_loss, torch.Tensor)
        assert pg_loss.dim() == 0
