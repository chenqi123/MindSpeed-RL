# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
import torch

from mindspeed_rl.utils.optimizer_module import OptimizerConfig

from tests.test_tools.dist_test import DistributedTest


class TestOptimizerConfig(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_optimizer_config_default_values(self):
        # Test that default values are set correctly
        config = OptimizerConfig()
        
        # General settings
        assert config.optimizer == 'adam'
        assert config.lr is None
        assert config.min_lr is None
        assert config.decoupled_lr is None
        assert config.decoupled_min_lr is None
        assert config.weight_decay == 0.01
        
        # Precision settings
        assert config.fp16 is False
        assert config.bf16 is False
        assert config.params_dtype == torch.float32
        
        # Loss scaling settings
        assert config.loss_scale is None
        assert config.initial_loss_scale == 2.0 ** 32
        assert config.min_loss_scale == 1.0
        assert config.loss_scale_window == 1000.0
        assert config.hysteresis == 2
        
        # Optimizer settings
        assert config.adam_beta1 == 0.9
        assert config.adam_beta2 == 0.999
        assert config.adam_eps == 1e-08
        assert config.sgd_momentum == 0.9
        
        # Distributed optimizer settings
        assert config.use_distributed_optimizer is False
        assert config.overlap_grad_reduce is False
        assert config.overlap_param_gather is False
        assert config.reuse_fp32_param is False
        
        # Miscellaneous settings
        assert config.clip_grad == 1.0
        assert config.log_num_zeros_in_grad is False
        assert config.barrier_with_L1_time is False
        assert config.timers is None