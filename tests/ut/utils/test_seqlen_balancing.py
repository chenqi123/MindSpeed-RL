# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
import numpy as np
import torch
from unittest.mock import patch, MagicMock

from mindspeed_rl.utils.seqlen_balancing import (
    karmarkar_karp,
    heapq_partition,
    get_seqlen_balanced_partitions,
    balanced_bin_packing,
    rearrange_micro_batches,
    get_reverse_idx
)

from tests.test_tools.dist_test import DistributedTest


class TestSeqlenBalancing(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_karmarkar_karp_basic(self):
        # Test basic Karmarkar-Karp algorithm
        seqlen_list = [10, 20, 30, 40, 50, 60]
        k_partitions = 2
        equal_size = False
        
        partitions = karmarkar_karp(seqlen_list, k_partitions, equal_size)
        
        # Should have 2 partitions
        assert len(partitions) == 2
        
        # Check that all indices are included
        all_indices = []
        for partition in partitions:
            all_indices.extend(partition)
        assert sorted(all_indices) == list(range(len(seqlen_list)))
        
        # Check that partitions are balanced (sums should be close)
        sum1 = sum(seqlen_list[i] for i in partitions[0])
        sum2 = sum(seqlen_list[i] for i in partitions[1])
        assert abs(sum1 - sum2) <= max(seqlen_list)  # Difference should be reasonable

    def test_karmarkar_karp_equal_size(self):
        # Test Karmarkar-Karp with equal size partitions
        seqlen_list = [10, 20, 30, 40, 50, 60]
        k_partitions = 2
        equal_size = True
        
        partitions = karmarkar_karp(seqlen_list, k_partitions, equal_size)
        
        # Should have 2 partitions
        assert len(partitions) == 2
        
        # Each partition should have equal number of items
        assert len(partitions[0]) == len(partitions[1]) == 3
        
        # Check that all indices are included
        all_indices = []
        for partition in partitions:
            all_indices.extend(partition)
        assert sorted(all_indices) == list(range(len(seqlen_list)))

    def test_karmarkar_karp_error_case(self):
        # Test error case for equal size partitioning
        seqlen_list = [10, 20, 30, 40, 50]  # 5 items, cannot be equally divided into 2 partitions
        k_partitions = 2
        equal_size = True
        
        with pytest.raises(ValueError):
            karmarkar_karp(seqlen_list, k_partitions, equal_size)

    def test_heapq_partition_basic(self):
        # Test basic heapq partitioning
        seqlen_list = [10, 20, 30, 40, 50, 60]
        k_partitions = 2
        equal_size = False
        
        partitions = heapq_partition(seqlen_list, k_partitions, equal_size)
        
        # Should have 2 partitions
        assert len(partitions) == 2
        
        # Check that all indices are included
        all_indices = []
        for partition in partitions:
            all_indices.extend(partition)
        assert sorted(all_indices) == list(range(len(seqlen_list)))
        
        # Check that partitions are balanced (sums should be close)
        sum1 = sum(seqlen_list[i] for i in partitions[0])
        sum2 = sum(seqlen_list[i] for i in partitions[1])
        assert abs(sum1 - sum2) <= max(seqlen_list)  # Difference should be reasonable

    def test_heapq_partition_equal_size(self):
        # Test heapq partitioning with equal size partitions
        seqlen_list = [10, 20, 30, 40, 50, 60]
        k_partitions = 2
        equal_size = True
        
        partitions = heapq_partition(seqlen_list, k_partitions, equal_size)
        
        # Should have 2 partitions
        assert len(partitions) == 2
        
        # Each partition should have equal number of items
        assert len(partitions[0]) == len(partitions[1]) == 3
        
        # Check that all indices are included
        all_indices = []
        for partition in partitions:
            all_indices.extend(partition)
        assert sorted(all_indices) == list(range(len(seqlen_list)))

    def test_get_seqlen_balanced_partitions(self):
        # Test the main partitioning function
        seqlen_list = [10, 20, 30, 40, 50, 60]
        k_partitions = 2
        equal_size = False
        
        partitions = get_seqlen_balanced_partitions(seqlen_list, k_partitions, equal_size)
        
        # Should have 2 partitions
        assert len(partitions) == 2
        
        # Check that all indices are included
        all_indices = []
        for partition in partitions:
            all_indices.extend(partition)
        assert sorted(all_indices) == list(range(len(seqlen_list)))
        
        # Check that partitions are sorted
        for partition in partitions:
            assert partition == sorted(partition)

    def test_get_seqlen_balanced_partitions_error(self):
        # Test error case for partitioning
        seqlen_list = [10, 20, 30]
        k_partitions = 4  # More partitions than items
        
        with pytest.raises(ValueError):
            get_seqlen_balanced_partitions(seqlen_list, k_partitions, False)

    def test_balanced_bin_packing_basic(self):
        # Test basic balanced bin packing
        seqlen_list = [10, 20, 30, 40, 50, 60]
        max_capacity = 100
        
        partitions = balanced_bin_packing(seqlen_list, max_capacity)
        
        # Should have at least 1 partition
        assert len(partitions) >= 1
        
        # Check that all indices are included
        all_indices = []
        for partition in partitions:
            all_indices.extend(partition)
        assert sorted(all_indices) == list(range(len(seqlen_list)))
        
        # Check that no partition exceeds max capacity
        for partition in partitions:
            partition_sum = sum(seqlen_list[i] for i in partition)
            assert partition_sum <= max_capacity

    def test_balanced_bin_packing_error(self):
        # Test error case for bin packing
        seqlen_list = [10, 20, 30, 40, 50, 60]
        max_capacity = 25  # Too small for some items
        
        with pytest.raises(ValueError):
            balanced_bin_packing(seqlen_list, max_capacity)

    def test_balanced_bin_packing_empty(self):
        # Test bin packing with empty list
        seqlen_list = []
        max_capacity = 100
        
        partitions = balanced_bin_packing(seqlen_list, max_capacity)
        
        assert partitions == []

    def test_rearrange_micro_batches_basic(self):
        # Test basic micro batch rearrangement
        seqlen_list = [10, 20, 30, 40, 50, 60]
        max_token_len = 100
        
        # Mock is_multimodal to return False
        with patch('mindspeed_rl.utils.seqlen_balancing.is_multimodal', return_value=False):
            partitions = rearrange_micro_batches(seqlen_list, max_token_len)
        
        # Should have at least 1 partition
        assert len(partitions) >= 1
        
        # Check that all indices are included
        all_indices = []
        for partition in partitions:
            all_indices.extend(partition)
        assert sorted(all_indices) == list(range(len(seqlen_list)))
        
        # Check that no partition exceeds max token length
        for partition in partitions:
            partition_sum = sum(seqlen_list[i] for i in partition)
            assert partition_sum <= max_token_len

    def test_rearrange_micro_batches_multimodal(self):
        # Test micro batch rearrangement for multimodal case
        seqlen_list = [10, 20, 30, 40, 50, 60]
        max_token_len = 100
        
        # Mock is_multimodal to return True
        with patch('mindspeed_rl.utils.seqlen_balancing.is_multimodal', return_value=True):
            # Mock balanced_bin_packing to return a fixed result
            with patch('mindspeed_rl.utils.seqlen_balancing.balanced_bin_packing') as mock_bin_packing:
                mock_bin_packing.return_value = [[0, 1, 2], [3, 4, 5]]
                partitions = rearrange_micro_batches(seqlen_list, max_token_len)
        
        # Should return the mocked result
        assert partitions == [[0, 1, 2], [3, 4, 5]]
        mock_bin_packing.assert_called_once_with(seqlen_list=seqlen_list, max_capacity=max_token_len)

    def test_rearrange_micro_batches_error(self):
        # Test error case for micro batch rearrangement
        seqlen_list = [10, 20, 30, 40, 50, 60]
        max_token_len = 25  # Too small for some items
        
        # Mock is_multimodal to return False
        with patch('mindspeed_rl.utils.seqlen_balancing.is_multimodal', return_value=False):
            with pytest.raises(ValueError):
                rearrange_micro_batches(seqlen_list, max_token_len)

    def test_rearrange_micro_batches_dynamic_max_batch_size(self):
        # Test micro batch rearrangement with dynamic max batch size
        seqlen_list = [10, 20, 30, 40, 50, 60]
        max_token_len = 100
        dynamic_max_batch_size = 2
        
        # Mock is_multimodal to return False
        with patch('mindspeed_rl.utils.seqlen_balancing.is_multimodal', return_value=False):
            partitions = rearrange_micro_batches(seqlen_list, max_token_len, dynamic_max_batch_size)
        
        # Should have at least 3 partitions (6 items / 2 = 3)
        assert len(partitions) >= 3
        
        # Check that all indices are included
        all_indices = []
        for partition in partitions:
            all_indices.extend(partition)
        assert sorted(all_indices) == list(range(len(seqlen_list)))
        
        # Check that no partition exceeds max token length
        for partition in partitions:
            partition_sum = sum(seqlen_list[i] for i in partition)
            assert partition_sum <= max_token_len

    def test_rearrange_micro_batches_distributed(self):
        # Test micro batch rearrangement in distributed setting
        seqlen_list = [10, 20, 30, 40, 50, 60]
        max_token_len = 100
        
        # Mock is_multimodal to return False
        with patch('mindspeed_rl.utils.seqlen_balancing.is_multimodal', return_value=False):
            # Mock dist.is_initialized to return True
            with patch('torch.distributed.is_initialized', return_value=True):
                # Mock dist.all_reduce
                with patch('torch.distributed.all_reduce') as mock_all_reduce:
                    # Mock the tensor to return a specific value
                    mock_tensor = MagicMock()
                    mock_tensor.cpu.return_value.item.return_value = 3
                    
                    # Create a context manager for torch.tensor
                    with patch('torch.tensor', return_value=mock_tensor):
                        partitions = rearrange_micro_batches(seqlen_list, max_token_len, dp_group=None)
        
        # Should have partitions
        assert len(partitions) >= 1
        
        # Check that all indices are included
        all_indices = []
        for partition in partitions:
            all_indices.extend(partition)
        assert sorted(all_indices) == list(range(len(seqlen_list)))
        
        # Check that no partition exceeds max token length
        for partition in partitions:
            partition_sum = sum(seqlen_list[i] for i in partition)
            assert partition_sum <= max_token_len
        
        # Verify distributed operations were called
        mock_all_reduce.assert_called_once()

    def test_get_reverse_idx(self):
        # Test reverse index mapping
        idx_map = [2, 0, 1, 3]
        expected_reverse = [1, 2, 0, 3]
        
        result = get_reverse_idx(idx_map)
        assert result == expected_reverse
        
        # Test with empty list
        assert get_reverse_idx([]) == []
        
        # Test with single element
        assert get_reverse_idx([0]) == [0]

    def test_comprehensive_scenario(self):
        # Test a comprehensive scenario with multiple functions
        seqlen_list = [15, 25, 35, 45, 55, 65, 75, 85]
        
        # Test Karmarkar-Karp
        kk_partitions = karmarkar_karp(seqlen_list, 2, False)
        assert len(kk_partitions) == 2
        
        # Test heapq partitioning
        hq_partitions = heapq_partition(seqlen_list, 2, False)
        assert len(hq_partitions) == 2
        
        # Test balanced bin packing
        bb_partitions = balanced_bin_packing(seqlen_list, 200)
        assert len(bb_partitions) >= 1
        
        # Test get_seqlen_balanced_partitions
        balanced_partitions = get_seqlen_balanced_partitions(seqlen_list, 2, False)
        assert len(balanced_partitions) == 2
        
        # Test rearrange_micro_batches
        with patch('mindspeed_rl.utils.seqlen_balancing.is_multimodal', return_value=False):
            micro_batches = rearrange_micro_batches(seqlen_list, 200)
        assert len(micro_batches) >= 1
        
        # Verify all functions include all indices
        for partitions in [kk_partitions, hq_partitions, bb_partitions, balanced_partitions, micro_batches]:
            all_indices = []
            for partition in partitions:
                all_indices.extend(partition)
            assert sorted(all_indices) == list(range(len(seqlen_list)))

    def test_edge_cases(self):
        # Test edge cases for all functions
        
        # Empty list
        assert balanced_bin_packing([], 100) == []
        
        # Single element
        partitions = balanced_bin_packing([50], 100)
        assert partitions == [[0]]
        
        # All elements same size
        seqlen_list = [10, 10, 10, 10, 10]
        partitions = balanced_bin_packing(seqlen_list, 30)
        # Should have 2 partitions (10*5 = 50, 50/30 ≈ 2 partitions)
        assert len(partitions) == 2
        
        # Very large elements
        seqlen_list = [90, 95, 100]
        partitions = balanced_bin_packing(seqlen_list, 100)
        # Should have 3 partitions (each element in its own partition)
        assert len(partitions) == 3
        
        # Test with equal size partitioning
        seqlen_list = [10, 20, 30, 40]
        partitions = karmarkar_karp(seqlen_list, 2, True)
        assert len(partitions) == 2
        assert len(partitions[0]) == len(partitions[1]) == 2