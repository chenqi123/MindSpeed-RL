# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
import torch

from mindspeed_rl.datasets.data_samplers import PretrainingSampler, PromptSampler
from tests.test_tools.dist_test import DistributedTest


class TestDataSamplers(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_pretraining_sampler_init(self):
        sampler = PretrainingSampler(
            total_samples=100,
            consumed_samples=0,
            micro_batch_size=4,
            data_parallel_rank=0,
            data_parallel_size=2
        )
        assert sampler.total_samples == 100
        assert sampler.consumed_samples == 0
        assert sampler.micro_batch_size == 4
        assert sampler.data_parallel_rank == 0
        assert sampler.micro_batch_times_data_parallel_size == 8
        assert sampler.drop_last is True

        sampler = PretrainingSampler(
            total_samples=100,
            consumed_samples=0,
            micro_batch_size=4,
            data_parallel_rank=0,
            data_parallel_size=2,
            drop_last=False
        )
        assert sampler.drop_last is False

        with pytest.raises(ValueError):
            PretrainingSampler(
                total_samples=0,
                consumed_samples=0,
                micro_batch_size=4,
                data_parallel_rank=0,
                data_parallel_size=2
            )

        with pytest.raises(ValueError):
            PretrainingSampler(
                total_samples=100,
                consumed_samples=100,
                micro_batch_size=4,
                data_parallel_rank=0,
                data_parallel_size=2
            )

        with pytest.raises(ValueError):
            PretrainingSampler(
                total_samples=100,
                consumed_samples=0,
                micro_batch_size=0,
                data_parallel_rank=0,
                data_parallel_size=2
            )

        with pytest.raises(ValueError):
            PretrainingSampler(
                total_samples=100,
                consumed_samples=0,
                micro_batch_size=4,
                data_parallel_rank=2,
                data_parallel_size=2
            )

    def test_pretraining_sampler_len(self):
        sampler = PretrainingSampler(
            total_samples=100,
            consumed_samples=0,
            micro_batch_size=4,
            data_parallel_rank=0,
            data_parallel_size=2
        )
        assert len(sampler) == 100

    def test_pretraining_sampler_get_start_end_idx(self):
        sampler = PretrainingSampler(
            total_samples=100,
            consumed_samples=0,
            micro_batch_size=4,
            data_parallel_rank=0,
            data_parallel_size=2
        )
        start, end = sampler.get_start_end_idx()
        assert start == 0
        assert end == 4

        sampler = PretrainingSampler(
            total_samples=100,
            consumed_samples=0,
            micro_batch_size=4,
            data_parallel_rank=1,
            data_parallel_size=2
        )
        start, end = sampler.get_start_end_idx()
        assert start == 4
        assert end == 8

    def test_pretraining_sampler_iter(self):
        sampler = PretrainingSampler(
            total_samples=10,
            consumed_samples=0,
            micro_batch_size=2,
            data_parallel_rank=0,
            data_parallel_size=2,
            drop_last=True
        )
        batches = list(sampler)
        assert len(batches) == 2
        assert batches[0] == [0, 1]
        assert batches[1] == [4, 5]

        sampler = PretrainingSampler(
            total_samples=10,
            consumed_samples=0,
            micro_batch_size=2,
            data_parallel_rank=0,
            data_parallel_size=2,
            drop_last=False
        )
        batches = list(sampler)
        assert len(batches) == 3
        assert batches[0] == [0, 1]
        assert batches[1] == [4, 5]
        assert batches[2] == [8, 9]

        sampler = PretrainingSampler(
            total_samples=10,
            consumed_samples=0,
            micro_batch_size=2,
            data_parallel_rank=1,
            data_parallel_size=2,
            drop_last=True
        )
        batches = list(sampler)
        assert len(batches) == 2
        assert batches[0] == [2, 3]
        assert batches[1] == [6, 7]

    def test_prompt_sampler_init(self):
        sampler = PromptSampler(
            total_samples=100,
            consumed_samples=0,
            batch_size=16
        )
        assert sampler.total_samples == 100
        assert sampler.consumed_samples == 0
        assert sampler.batch_size == 16
        assert sampler.drop_last is True

        sampler = PromptSampler(
            total_samples=100,
            consumed_samples=0,
            batch_size=16,
            drop_last=False
        )
        assert sampler.drop_last is False

    def test_prompt_sampler_len(self):
        sampler = PromptSampler(
            total_samples=100,
            consumed_samples=0,
            batch_size=16
        )
        assert len(sampler) == 100

    def test_prompt_sampler_iter(self):
        sampler = PromptSampler(
            total_samples=10,
            consumed_samples=0,
            batch_size=4,
            drop_last=True
        )
        batches = list(sampler)
        assert len(batches) == 2
        assert batches[0] == [0, 1, 2, 3]
        assert batches[1] == [4, 5, 6, 7]

        sampler = PromptSampler(
            total_samples=10,
            consumed_samples=0,
            batch_size=4,
            drop_last=False
        )
        batches = list(sampler)
        assert len(batches) == 3
        assert batches[0] == [0, 1, 2, 3]
        assert batches[1] == [4, 5, 6, 7]
        assert batches[2] == [8, 9]

        sampler = PromptSampler(
            total_samples=10,
            consumed_samples=5,
            batch_size=4,
            drop_last=False
        )
        batches = list(sampler)
        assert batches[0] == [5, 6, 7, 8]
        assert batches[1] == [9]
        