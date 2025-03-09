# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
import unittest
from unittest.mock import MagicMock, patch
import torch

from mindspeed_rl.models.loss import BaseLossFunc
from mindspeed_rl.models.loss.grpo_actor_loss_func import GRPOActorLossFunc
from mindspeed_rl.trainer.utils.core_algos import AdaptiveKLController


class TestGRPOActorLossFunc(unittest.TestCase):

    def setUp(self):
        self.loss_func = GRPOActorLossFunc()

    def tearDown(self) -> None:
        del self.loss_func

    def test_compute_loss_forward_only(self):
        batch = {'responses': torch.randn(10, 5), 'attention_mask': torch.randn(10, 5).zero_(),
                 'prompt_length': torch.randn(10, 5), 'response_length': torch.randn(10, 5)}
        log_probs = torch.randn(10, 5)
        output = torch.randn(10, 5)

        with patch.object(BaseLossFunc, "compute_log_probs", return_value=log_probs):
            result = self.loss_func.compute_loss(output, batch, forward_only=True)
            self.assertTrue(torch.equal(result, log_probs))
            self.loss_func.compute_log_probs.assert_called_once_with(output=output, batch=batch)


    def test_compute_loss_not_forward_only(self):
        output = torch.randn(10, 5)
        batch = {'responses': torch.randn(10, 5), 'attention_mask': torch.randn(10, 5).zero_(),
                 'prompt_length': torch.randn(10, 5), 'response_length': torch.randn(10, 5)}
        log_probs = torch.randn(10, 5)
        response_mask, old_log_prob, advantages, ref_log_prob = torch.randn(10, 5), \
            torch.randn(10, 5), torch.randn(10, 5), torch.randn(10, 5)

        self.loss_func._get_policy_loss_input = MagicMock(return_value=(response_mask, old_log_prob, advantages, ref_log_prob))

        with patch.object(BaseLossFunc, "compute_log_probs", return_value=log_probs):
            meta_info = {'clip_ratio': 0.2,
                        'kl_ctrl': AdaptiveKLController(init_kl_coef=0.01, target_kl=0.01, horizon=10)}
            self.loss_func.add_loss_meta_info(meta_info)
            result = self.loss_func.compute_loss(output, batch, forward_only=False)
            self.assertIsNotNone(result[0])
            self.loss_func.compute_log_probs.assert_called_once_with(output=output, batch=batch)

if __name__ == '__main__':
    unittest.main()