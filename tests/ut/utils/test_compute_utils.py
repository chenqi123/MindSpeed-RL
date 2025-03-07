# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
import unittest
from unittest.mock import patch
from unittest.mock import MagicMock


class TestAdaptiveKLController(unittest.TestCase):
    def setUp(self):
        from mindspeed_rl.trainer.utils.compute_utils import AdaptiveKLController
        self.controller = AdaptiveKLController(init_kl_coef=1.0, target_kl=0.1, horizon=100)

    def test_update_with_positive_error(self):
        self.controller.update(0.2, 50)
        self.assertAlmostEqual(self.controller.value, 1.1)

    def test_update_with_negative_error(self):
        self.controller.update(0.05, 50)
        self.assertAlmostEqual(self.controller.value, 0.9)


class TestFixedKLController(unittest.TestCase):

    def setUp(self):
        from mindspeed_rl.trainer.utils.compute_utils import FixedKLController
        self.controller = FixedKLController(kl_coef=0.5)

    def test_update_with_valid_input(self):
        current_kl = 10
        n_steps = 20
        self.controller.update(current_kl, n_steps)


class TestComputeGaeAdvantageReturn(unittest.TestCase):
    def test_compute_gae_advantage_return(self):
        from mindspeed_rl.trainer.utils.compute_utils import compute_gae_advantage_return
        import torch
        token_level_rewards = torch.tensor([[1.0, 2.0, 3.0]])
        values = torch.tensor([[0.5, 1.0, 1.5]])
        eos_mask = torch.tensor([[True, True, True]])
        gamma = torch.tensor(0.0)
        lam = torch.tensor(0.95)

        advantages, returns = compute_gae_advantage_return(token_level_rewards, values, eos_mask, gamma, lam)

        expected_advantages = torch.tensor([[-1.0, 0.0, 1.0]])
        expected_returns = torch.tensor([[1.0, 2.0, 3.0]])
        self.assertTrue(torch.equal(advantages, expected_advantages))
        self.assertTrue(torch.equal(returns, expected_returns))


class TestComputeGroupNormAdvantageReturn(unittest.TestCase):
    def test_compute_group_norm_advantage_return(self):
        import torch
        from mindspeed_rl.trainer.utils.compute_utils import compute_group_norm_advantage_return
        token_level_rewards = torch.tensor([[1.0]])
        eos_mask = torch.tensor([[True, True], [True, True]])
        expected_advantages = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
        expected_returns = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
        advantages, returns = compute_group_norm_advantage_return(token_level_rewards, eos_mask)
        self.assertTrue(torch.allclose(advantages, expected_advantages))
        self.assertTrue(torch.allclose(returns, expected_returns))


class TestGetLastReward(unittest.TestCase):
    def test_get_last_reward(self):
        import torch
        from mindspeed_rl.trainer.utils.compute_utils import get_last_reward
        rm_scores = torch.tensor([1.0, 2.0, 3.0, 4.0])
        n_sample_batch = 2
        expected_output = torch.tensor([-0.7071, 0.7071, -0.7071, 0.7071])
        self.assertTrue(torch.allclose(get_last_reward(rm_scores, n_sample_batch), expected_output, atol=1e-4))


if __name__ == '__main__':
    unittest.main()