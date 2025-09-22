# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import os
import tempfile
import pytest
import numpy as np
import torch

from mindspeed_rl.datasets.utils import (
    cyclic_iter,
    get_train_valid_test_num_samples,
    build_data_iter,
    get_prompt_index,
    _infer_seqlen,
    _build_index_mappings,
    _build_sequential_idx,
    _build_shuffle_idx
)

from tests.test_tools.dist_test import DistributedTest


class TestUtils(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_get_train_valid_test_num_samples(self):
        train_samples, valid_samples, test_samples = get_train_valid_test_num_samples(
            train_samples=1000, train_iters=100, global_batch_size=10, eval_interval=10, eval_iters=5
        )
        assert train_samples == 1000
        assert valid_samples == 550
        assert test_samples == 550
        
        train_samples, valid_samples, test_samples = get_train_valid_test_num_samples(
            train_samples=None, train_iters=100, global_batch_size=10, eval_interval=10, eval_iters=5
        )
        assert train_samples == 100 * 10
        assert valid_samples == (100 // 10 + 1) * 5 * 10
        assert test_samples == (100 // 10 + 1) * 5 * 10

    def test_build_data_iter(self):
        mock_dataloader = [1, 2, 3]
        iterator = build_data_iter(mock_dataloader, 'single')
        results = list(iterator)
        assert results == [1, 2, 3]
        
        iterator = build_data_iter(mock_dataloader, 'cyclic')
        results = [next(iterator) for _ in range(6)]
        assert results == [1, 2, 3, 1, 2, 3]
        
        external_iterator = iter([4, 5, 6])
        iterator = build_data_iter(external_iterator, 'external')
        assert iterator is external_iterator
        
        with pytest.raises(ValueError):
            build_data_iter(mock_dataloader, 'invalid')
            
        iterator = build_data_iter(None, 'single')
        assert iterator is None

    def test_get_prompt_index(self):
        labels = [1, 2, 3, 4, 5]
        ignored_label = -100
        begin_list, end_list = get_prompt_index(labels, ignored_label)
        assert begin_list == []
        assert end_list == []
        
        labels = [1, -100, -100, 4, 5]
        begin_list, end_list = get_prompt_index(labels, ignored_label)
        assert begin_list == [1]
        assert end_list == [3]
        
        labels = [1, -100, 3, -100, -100, 6]
        begin_list, end_list = get_prompt_index(labels, ignored_label)
        assert begin_list == [1, 3]
        assert end_list == [2, 5]
        
        labels = [-100, -100, 3, 4, 5]
        begin_list, end_list = get_prompt_index(labels, ignored_label)
        assert begin_list == [0]
        assert end_list == [2]
        
        labels = [1, 2, 3, -100, -100]
        begin_list, end_list = get_prompt_index(labels, ignored_label)
        assert begin_list == [3]
        assert end_list == []

    def test_infer_seqlen(self):
        source_len, target_len = 10, 5
        cutoff_len = 20
        new_source, new_target = _infer_seqlen(source_len, target_len, cutoff_len)
        assert new_source == 10
        assert new_target == 5
        
        source_len, target_len = 5, 20
        cutoff_len = 15
        new_source, new_target = _infer_seqlen(source_len, target_len, cutoff_len)
        assert new_source == 5
        assert new_target == 10
        
        source_len, target_len = 20, 30
        cutoff_len = 40
        new_source, new_target = _infer_seqlen(source_len, target_len, cutoff_len)
        assert new_source == 16
        assert new_target == 24
        
        source_len, target_len = 0, 30
        cutoff_len = 20
        new_source, new_target = _infer_seqlen(source_len, target_len, cutoff_len)
        assert new_source == 0
        assert new_target == 20
        
        source_len, target_len = 30, 0
        cutoff_len = 20
        new_source, new_target = _infer_seqlen(source_len, target_len, cutoff_len)
        assert new_source == 20
        assert new_target == 0

    def test_build_sequential_idx(self):
        result = _build_sequential_idx(5, 10)
        expected = np.array([10, 11, 12, 13, 14], dtype=np.int64)
        np.testing.assert_array_equal(result, expected)
        
        result = _build_sequential_idx(0, 10)
        expected = np.array([], dtype=np.int64)
        np.testing.assert_array_equal(result, expected)
        
        result = _build_sequential_idx(3, 0)
        expected = np.array([0, 1, 2], dtype=np.int64)
        np.testing.assert_array_equal(result, expected)

    def test_build_shuffle_idx(self):
        np_rng = np.random.RandomState(seed=42)
        result = _build_shuffle_idx(5, 10, np_rng, no_shuffle=False)
        
        expected_values = set(range(10, 15))
        assert set(result) == expected_values
        assert not np.array_equal(result, np.array([10, 11, 12, 13, 14]))
        
        result = _build_shuffle_idx(5, 10, np_rng, no_shuffle=True)
        expected = np.array([10, 11, 12, 13, 14], dtype=np.int64)
        np.testing.assert_array_equal(result, expected)
        
        result = _build_shuffle_idx(0, 10, np_rng, no_shuffle=False)
        expected = np.array([], dtype=np.int64)
        np.testing.assert_array_equal(result, expected)

    def test_build_index_mappings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            class MockParallelState:
                @staticmethod
                def get_data_parallel_group():
                    return None
                
                @staticmethod
                def get_pipeline_model_parallel_group():
                    return None
                
                @staticmethod
                def get_context_parallel_group():
                    return None
            
            name = "test"
            data_prefix = os.path.join(tmpdir, "test_data")
            start_index = 0
            nb_documents = 10
            num_samples = 20
            seed = 42
            full_shuffle_instruction_dataset = False
            parallel_state = MockParallelState()
            no_shuffle = False
            
            shuffle_idx = _build_index_mappings(
                name=name,
                data_prefix=data_prefix,
                start_index=start_index,
                nb_documents=nb_documents,
                num_samples=num_samples,
                seed=seed,
                full_shuffle_instruction_dataset=full_shuffle_instruction_dataset,
                parallel_state=parallel_state,
                no_shuffle=no_shuffle
            )
            
            assert len(shuffle_idx) >= num_samples
            assert all(0 <= idx < nb_documents for idx in shuffle_idx)
            
            expected_filename = f"{data_prefix}_{name}_indexmap_{num_samples}ns_{seed}s_nb{nb_documents}_decoder_packed_shuffle_idx.npy"
            assert os.path.exists(expected_filename)
            
            shuffle_idx_no_shuffle = _build_index_mappings(
                name=name,
                data_prefix=data_prefix + "_noshuffle",
                start_index=start_index,
                nb_documents=nb_documents,
                num_samples=num_samples,
                seed=seed,
                full_shuffle_instruction_dataset=full_shuffle_instruction_dataset,
                parallel_state=parallel_state,
                no_shuffle=True
            )
            
            first_epoch = shuffle_idx_no_shuffle[:nb_documents]
            expected = np.arange(start_index, start_index + nb_documents)
            np.testing.assert_array_equal(first_epoch, expected)
