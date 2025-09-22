# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
import numpy as np
import torch

from mindspeed_rl.utils.remove_padding import (
    preprocess_packed_seqs,
    postprocess_packed_seqs
)

from tests.test_tools.dist_test import DistributedTest


class TestRemovePadding(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_preprocess_packed_seqs_basic(self):
        # Test basic functionality with simple input
        batch_size, seq_len = 2, 6
        input_ids = torch.tensor([
            [1, 2, 3, 4, 0, 0],  # Sequence with padding
            [5, 6, 7, 8, 9, 10]  # Full sequence
        ], dtype=torch.long)
        
        labels = torch.tensor([
            [11, 12, 13, 14, 0, 0],  # Sequence with padding
            [15, 16, 17, 18, 19, 20]  # Full sequence
        ], dtype=torch.long)
        
        attention_mask_1d = torch.tensor([
            [1, 1, 1, 1, 0, 0],  # Mask for first sequence
            [1, 1, 1, 1, 1, 1]   # Mask for second sequence
        ], dtype=torch.int32)
        
        tp_size = 2
        
        # Call the function
        result = preprocess_packed_seqs(input_ids, labels, attention_mask_1d, tp_size)
        input_ids_packed, position_ids_packed, labels_packed, seqlens_in_batch, cu_seqlens_padded = result
        
        # Verify output shapes
        assert input_ids_packed.shape == (1, 10)  # 4 (seq1) + 6 (seq2) = 10
        assert position_ids_packed.shape == (1, 10)
        assert labels_packed.shape == (1, 10)
        assert seqlens_in_batch.shape == (2,)
        assert cu_seqlens_padded.shape == (3,)  # batch_size + 1
        
        # Verify sequence lengths
        assert seqlens_in_batch.tolist() == [4, 6]  # Actual lengths without padding
        
        # Verify cumulative lengths
        assert cu_seqlens_padded.tolist() == [0, 4, 10]  # 0, 4 (seq1), 4+6 (seq2)
        
        # Verify packed input IDs
        expected_input_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        assert input_ids_packed[0].tolist() == expected_input_ids
        
        # Verify packed labels
        expected_labels = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        assert labels_packed[0].tolist() == expected_labels
        
        # Verify position IDs (each sequence should have positions starting from 0)
        expected_positions = [0, 1, 2, 3, 0, 1, 2, 3, 4, 5]
        assert position_ids_packed[0].tolist() == expected_positions

    def test_preprocess_packed_seqs_with_padding_alignment(self):
        # Test with TP size alignment requirement
        batch_size, seq_len = 2, 6
        input_ids = torch.tensor([
            [1, 2, 3, 0, 0, 0],  # Sequence with length 3 (needs padding to multiple of 4)
            [4, 5, 6, 7, 8, 9]   # Sequence with length 6 (needs padding to multiple of 4)
        ], dtype=torch.long)
        
        labels = torch.tensor([
            [10, 11, 12, 0, 0, 0],  # Sequence with length 3
            [13, 14, 15, 16, 17, 18]  # Sequence with length 6
        ], dtype=torch.long)
        
        attention_mask_1d = torch.tensor([
            [1, 1, 1, 0, 0, 0],  # Mask for first sequence
            [1, 1, 1, 1, 1, 1]   # Mask for second sequence
        ], dtype=torch.int32)
        
        tp_size = 4  # Requires sequences to be multiples of 4
        
        # Call the function
        result = preprocess_packed_seqs(input_ids, labels, attention_mask_1d, tp_size)
        input_ids_packed, position_ids_packed, labels_packed, seqlens_in_batch, cu_seqlens_padded = result
        
        # Verify output shapes
        # First sequence: 3 + 1 padding = 4
        # Second sequence: 6 + 2 padding = 8
        # Total: 4 + 8 = 12
        assert input_ids_packed.shape == (1, 12)
        assert position_ids_packed.shape == (1, 12)
        assert labels_packed.shape == (1, 12)
        
        # Verify sequence lengths
        assert seqlens_in_batch.tolist() == [3, 6]  # Actual lengths without padding
        
        # Verify cumulative lengths with padding
        # First sequence: 3 + 1 = 4
        # Second sequence: 6 + 2 = 8
        # Cumulative: 0, 4, 12
        assert cu_seqlens_padded.tolist() == [0, 4, 12]
        
        # Verify packed input IDs (padding should be zeros)
        expected_input_ids = [1, 2, 3, 0, 4, 5, 6, 7, 8, 9, 0, 0]
        assert input_ids_packed[0].tolist() == expected_input_ids
        
        # Verify packed labels
        expected_labels = [10, 11, 12, 0, 13, 14, 15, 16, 17, 18, 0, 0]
        assert labels_packed[0].tolist() == expected_labels
        
        # Verify position IDs (each sequence should have positions starting from 0)
        expected_positions = [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]
        assert position_ids_packed[0].tolist() == expected_positions

    def test_preprocess_packed_seqs_error_case(self):
        # Test error case with mismatched shapes
        input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        labels = torch.tensor([[4, 5, 6]], dtype=torch.long)
        attention_mask_1d = torch.tensor([[1, 1]], dtype=torch.int32)  # Wrong shape
        tp_size = 2
        
        with pytest.raises(ValueError):
            preprocess_packed_seqs(input_ids, labels, attention_mask_1d, tp_size)

    def test_postprocess_packed_seqs_basic(self):
        # Test basic postprocessing without truncation
        batch_size, seq_len = 2, 6
        
        # Create a mock output tensor (e.g., logits from model)
        output = torch.tensor([[
            [0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8],  # First sequence
            [0.9, 1.0], [1.1, 1.2], [1.3, 1.4], [1.5, 1.6]   # Second sequence
        ]], dtype=torch.float32)
        
        seqlens_in_batch = torch.tensor([4, 4], dtype=torch.int32)  # Both sequences have length 4
        cu_seqlens_padded = torch.tensor([0, 4, 8], dtype=torch.int32)  # Cumulative lengths
        
        # Call the function
        result = postprocess_packed_seqs(output, seqlens_in_batch, cu_seqlens_padded, seq_len)
        
        # Verify output shape
        assert result.shape == (batch_size, seq_len, 2)  # (batch_size, seq_len, feature_dim)
        
        # Verify first sequence
        assert torch.allclose(result[0, :4], output[0, :4])  # First 4 elements should match
        assert torch.all(result[0, 4:] == 0)  # Padding should be zeros
        
        # Verify second sequence
        assert torch.allclose(result[1, :4], output[0, 4:8])  # Next 4 elements should match
        assert torch.all(result[1, 4:] == 0)  # Padding should be zeros

    def test_postprocess_packed_seqs_error_case(self):
        # Test error case with invalid output shape
        output = torch.tensor([[
            [0.1, 0.2], [0.3, 0.4]
        ], [
            [0.5, 0.6], [0.7, 0.8]
        ]], dtype=torch.float32)  # Shape (2, 2, 2) instead of (1, ...)
        
        seqlens_in_batch = torch.tensor([2], dtype=torch.int32)
        cu_seqlens_padded = torch.tensor([0, 2], dtype=torch.int32)
        seq_len = 2
        
        with pytest.raises(ValueError):
            postprocess_packed_seqs(output, seqlens_in_batch, cu_seqlens_padded, seq_len)

    def test_integration_preprocess_postprocess(self):
        # Test integration of preprocess and postprocess functions
        batch_size, seq_len = 3, 8
        tp_size = 4
        
        # Create test data
        input_ids = torch.tensor([
            [1, 2, 3, 4, 0, 0, 0, 0],      # Length 4
            [5, 6, 7, 8, 9, 10, 0, 0],     # Length 6
            [11, 12, 13, 14, 15, 16, 17, 18]  # Length 8
        ], dtype=torch.long)
        
        labels = torch.tensor([
            [21, 22, 23, 24, 0, 0, 0, 0],      # Length 4
            [25, 26, 27, 28, 29, 30, 0, 0],     # Length 6
            [31, 32, 33, 34, 35, 36, 37, 38]    # Length 8
        ], dtype=torch.long)
        
        attention_mask_1d = torch.tensor([
            [1, 1, 1, 1, 0, 0, 0, 0],      # Mask for first sequence
            [1, 1, 1, 1, 1, 1, 0, 0],      # Mask for second sequence
            [1, 1, 1, 1, 1, 1, 1, 1]       # Mask for third sequence
        ], dtype=torch.int32)
        
        # Preprocess
        preprocess_result = preprocess_packed_seqs(input_ids, labels, attention_mask_1d, tp_size)
        input_ids_packed, position_ids_packed, labels_packed, seqlens_in_batch, cu_seqlens_padded = preprocess_result
        
        # Create a mock model output (same shape as input_ids_packed but with float values)
        output_packed = torch.randn_like(input_ids_packed, dtype=torch.float32)
        
        # Postprocess
        result = postprocess_packed_seqs(
            output_packed, seqlens_in_batch, cu_seqlens_padded, seq_len
        )
        
        # Verify output shape
        assert result.shape == (batch_size, seq_len)
        
        # Verify that non-padded positions contain the original values
        # and padded positions are zeros
        for i in range(batch_size):
            seq_len_i = seqlens_in_batch[i].item()
            start_idx = cu_seqlens_padded[i].item()
            
            # Check that the non-padded part matches the packed output
            assert torch.allclose(
                result[i, :seq_len_i],
                output_packed[0, start_idx:start_idx + seq_len_i]
            )
            
            # Check that the padded part is zeros
            assert torch.all(result[i, seq_len_i:] == 0)

    def test_edge_cases(self):
        # Test edge cases
        
        # Empty sequences
        input_ids = torch.tensor([[0, 0, 0]], dtype=torch.long)
        labels = torch.tensor([[0, 0, 0]], dtype=torch.long)
        attention_mask_1d = torch.tensor([[0, 0, 0]], dtype=torch.int32)
        tp_size = 2
        
        result = preprocess_packed_seqs(input_ids, labels, attention_mask_1d, tp_size)
        input_ids_packed, position_ids_packed, labels_packed, seqlens_in_batch, cu_seqlens_padded = result
        
        assert seqlens_in_batch.tolist() == [0]
        assert cu_seqlens_padded.tolist() == [0, 0]  # No elements, no padding needed
        
        # Single element sequences
        input_ids = torch.tensor([[1, 0, 0]], dtype=torch.long)
        labels = torch.tensor([[2, 0, 0]], dtype=torch.long)
        attention_mask_1d = torch.tensor([[1, 0, 0]], dtype=torch.int32)
        tp_size = 2
        
        result = preprocess_packed_seqs(input_ids, labels, attention_mask_1d, tp_size)
        input_ids_packed, position_ids_packed, labels_packed, seqlens_in_batch, cu_seqlens_padded = result
        
        assert seqlens_in_batch.tolist() == [1]
        assert cu_seqlens_padded.tolist() == [0, 2]  # 1 + 1 padding = 2
        assert input_ids_packed[0].tolist() == [1, 0]  # Original value + padding
        assert labels_packed[0].tolist() == [2, 0]  # Original value + padding
        assert position_ids_packed[0].tolist() == [0, 1]  # Positions for the sequence

    def test_device_placement(self):
        # Test that functions work on different devices
        if not torch.npu.is_available():
            pytest.skip("NPU not available, skipping device placement test")
        
        # Create test data on NPU
        device = "npu"
        input_ids = torch.tensor([[1, 2, 3, 0]], dtype=torch.long).to(device)
        labels = torch.tensor([[4, 5, 6, 0]], dtype=torch.long).to(device)
        attention_mask_1d = torch.tensor([[1, 1, 1, 0]], dtype=torch.int32).to(device)
        tp_size = 2
        
        # Preprocess
        result = preprocess_packed_seqs(input_ids, labels, attention_mask_1d, tp_size)
        input_ids_packed, position_ids_packed, labels_packed, seqlens_in_batch, cu_seqlens_padded = result
        
        # Verify all outputs are on NPU
        assert input_ids_packed.device.type == "npu"
        assert position_ids_packed.device.type == "npu"
        assert labels_packed.device.type == "npu"
        assert seqlens_in_batch.device.type == "npu"
        assert cu_seqlens_padded.device.type == "npu"
        
        # Create a mock output on NPU
        output_packed = torch.randn_like(input_ids_packed, dtype=torch.float32).to(device)
        
        # Postprocess
        result = postprocess_packed_seqs(
            output_packed, seqlens_in_batch, cu_seqlens_padded, 4
        )
        
        # Verify output is on NPU
        assert result.device.type == "npu"
