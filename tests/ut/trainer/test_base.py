# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import math
import pytest
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

from mindspeed_rl.trainer.base import RayBaseTrainer
from mindspeed_rl.utils.loggers import WandbLogger
from tests.test_tools.dist_test import DistributedTest


class TestRayBaseTrainer(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_initialization_adaptive_kl_invalid_horizon(self):
        with pytest.raises(ValueError) as excinfo:
            RayBaseTrainer(
                kl_ctrl_type='adaptive',
                init_kl_coef=0.001,
                kl_horizon=0,
                kl_target=100.0
            )
        assert "horizon must be larger than 0" in str(excinfo.value)

    def test_initialization_invalid_kl_type(self):
        with pytest.raises(NotImplementedError):
            RayBaseTrainer(kl_ctrl_type='invalid_type')

    def test_wandb_initialization(self):
        kwargs = {"use_wandb": True, "project": "test_project", "name": "test_run"}
        trainer = RayBaseTrainer(**kwargs)
        assert isinstance(trainer.wandb, WandbLogger)

    def test_tensorboard_initialization(self):
        kwargs = {"use_tensorboard": True}
        trainer = RayBaseTrainer(**kwargs)
        assert isinstance(trainer.tensorboard, SummaryWriter)

    def test_tensorboard_not_created_when_wandb_exists(self):
        kwargs = {"use_wandb": True, "use_tensorboard": True}
        trainer = RayBaseTrainer(**kwargs)
        assert trainer.wandb is not None
        assert trainer.tensorboard is None

    def test_fit_method(self):
        trainer = RayBaseTrainer()
        data_loader = DataLoader([])
        trainer.fit(data_loader)  # Should not raise exception

    def test_save_checkpoint_method(self):
        trainer = RayBaseTrainer()
        trainer.save_checkpoint(10)  # Should not raise exception

    def test_transfer_dock_init(self):
        trainer = RayBaseTrainer()
        trainer.transfer_dock_init()  # Should not raise exception

    def test_default_parameters(self):
        trainer = RayBaseTrainer()
        assert trainer.global_batch_size == 32
        assert trainer.micro_batch_size == 1
        assert trainer.n_samples_per_prompt == 1
        assert math.isclose(trainer.missing_eos_penalty, 1.0)
        assert math.isclose(trainer.gamma, 1.0)
        assert math.isclose(trainer.lam, 0.95)
        assert trainer.adv_estimator == "group_norm"
        assert trainer.kl_penalty == "low_var_kl"
        assert trainer.kl_ctrl_type == "fixed"
        assert trainer.kl_horizon == 1000
        assert math.isclose(trainer.kl_target, 100.0)
        assert math.isclose(trainer.init_kl_coef, 0.001)
        assert trainer.blocking is False
        assert trainer.async_engine is False
        assert trainer.guarantee_order is False
        assert trainer.use_dp_batch_balance is False
        assert math.isclose(trainer.num_cpus_for_local_task, 0.1)
        assert trainer.partial_rollout_max_split == 1
        assert trainer.use_kl_in_reward is False
        assert trainer.train_iters == 1
        assert trainer.save_interval == 1
        assert trainer.tokenizer is None
        assert trainer.dataset_additional_keys is None
        assert trainer.actor_worker is None
        assert trainer.ref_worker is None
        assert trainer.reward_list is None
        assert trainer.critic_worker is None
        assert trainer.vit_worker is None
        assert trainer.kwargs == {}
