# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import os
import json
import tempfile
from unittest.mock import patch, MagicMock
import pytest
import numpy as np
import torch

from mindspeed_rl.utils.utils import (
    get_current_dp_range_indexes,
    synchronize_time,
    generate_position_ids,
    generate_mask,
    get_tune_attention_mask,
    append_to_dict,
    extract_from_dict,
    num_floating_point_operations,
    get_batch_metrices_mean,
    seed_all,
    save_json,
    MsProbe,
    get_attr_wrapped_model,
    is_multimodal
)

from tests.test_tools.dist_test import DistributedTest


class TestUtils(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_get_current_dp_range_indexes(self):
        # Test normal case
        result = get_current_dp_range_indexes(2, 4, 0)
        assert result == [[0, 1], [2, 3]]
        
        # Test with different experience count
        result = get_current_dp_range_indexes(3, 6, 0)
        assert result == [[0, 1, 2], [3, 4, 5]]
        
        # Test with different dp_rank
        result = get_current_dp_range_indexes(2, 4, 1)
        assert result == [[4, 5], [6, 7]]

    @patch('torch.distributed.all_reduce')
    def test_synchronize_time(self, mock_all_reduce):
        # Mock the all_reduce operation
        mock_tensor = torch.tensor([1640995200.0])  # Fixed timestamp
        mock_all_reduce.return_value = None
        
        # Test time synchronization
        result = synchronize_time()
        assert mock_all_reduce.called

    def test_generate_position_ids(self):
        # Create test input tensor
        input_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
        
        # Generate position IDs
        result = generate_position_ids(input_ids)
        
        # Verify results
        assert len(result) == 2
        assert result[0] == [0, 1, 2, 3]
        assert result[1] == [0, 1, 2, 3]

    def test_generate_mask(self):
        # Create test data
        data_pad = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
        seq_lengths = torch.tensor([3, 2])
        
        # Generate mask
        result = generate_mask(data_pad, seq_lengths)
        
        # Verify results
        expected = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.int64)
        assert torch.equal(result, expected)

    def test_get_tune_attention_mask(self):
        # Create test attention mask
        attention_mask_1d = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.float32)
        
        # Test with right padding
        result = get_tune_attention_mask(attention_mask_1d, True, "right")
        assert result.shape == (2, 1, 4, 4)
        
        # Test with left padding
        result = get_tune_attention_mask(attention_mask_1d, True, "left")
        assert result.shape == (2, 1, 4, 4)

    def test_append_to_dict(self):
        # Test data
        data = {'a': [1, 2], 'b': [3]}
        new_data = {'a': 4, 'b': 5, 'c': 6}
        
        # Append new data
        append_to_dict(data, new_data)
        
        # Verify results
        assert data.get('a') == [1, 2, 4]
        assert data.get('b') == [3, 5]
        assert data.get('c') == [6]

    def test_extract_from_dict(self):
        # Test data
        data = {'a': [1, 2, 3, 4], 'b': [5, 6, 7, 8]}
        index_list = [0, 2]
        
        # Extract data
        result = extract_from_dict(data, index_list)
        
        # Verify results
        assert result['a'] == [1, 3]
        assert result['b'] == [5, 7]

    def test_num_floating_point_operations(self):
        # Mock args object
        class MockArgs:
            def __init__(self):
                self.kv_channels = 64
                self.num_attention_heads = 8
                self.hidden_size = 512
                self.num_layers = 6
                self.seq_length = 1024
                self.group_query_attention = False
                self.num_experts = None
                self.moe_router_topk = 1
                self.swiglu = True
                self.padded_vocab_size = 32000
                self.ffn_hidden_size = 2048
                self.num_query_groups = 8
        
        args = MockArgs()
        batch_size = 32
        
        # Calculate FLOPs
        result = num_floating_point_operations(args, batch_size)
        
        # Verify result is a positive number
        assert result > 0

    def test_get_batch_metrices_mean(self):
        # Test data
        metrics_list = [
            {'loss': 2.0, 'accuracy': 0.8},
            {'loss': 1.5, 'accuracy': 0.9},
            {'loss': 1.0, 'accuracy': 0.95}
        ]
        
        # Calculate mean
        result = get_batch_metrices_mean(metrics_list)
        
        # Verify results
        assert pytest.approx(result['loss'].item(), 0.01) == 1.5
        assert pytest.approx(result['accuracy'].item(), 0.01) == 0.883

    def test_seed_all(self):
        # Test that seed_all runs without error
        seed_all(42)
        
        # Verify that environment variables are set
        assert os.environ['PYTHONHASHSEED'] == '42'
        assert os.environ['HCCL_DETERMINISTIC'] == 'True'
        assert os.environ['LCCL_DETERMINISTIC'] == '1'

    def test_save_json(self):
        # Test data with various types
        test_data = {
            'string': 'hello',
            'number': 42,
            'float': 3.14,
            'bool': True,
            'list': [1, 2, 3],
            'nested': {
                'key': 'value',
                'array': [{'a': 1}, {'b': 2}]
            }
        }
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            # Save JSON
            save_json(test_data, temp_path)
            
            # Load and verify
            with open(temp_path, 'r') as f:
                loaded_data = json.load(f)
            
            assert loaded_data['string'] == 'hello'
            assert loaded_data['number'] == 42
            assert loaded_data['float'] == 3.14
            assert loaded_data['bool'] is True
            assert loaded_data['list'] == [1, 2, 3]
            assert loaded_data['nested']['key'] == 'value'
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_msprobe_class_methods(self):
        # Test MsProbe class methods
        assert not MsProbe.enabled
        
        # Mock config
        mock_config = MagicMock()
        mock_config.msprobe = True
        mock_config.dump_path = "/tmp"
        mock_config.configurations_dump = True
        mock_config.key_data_dump = True
        mock_config.reference_dump = False
        mock_config.actor_train_dump = False
        mock_config.actor_infer_dump = False
        mock_config.critic_train_dump = False
        
        # Test config_init with import error
        with patch.dict('sys.modules', {'msprobe.core': None, 'msprobe.pytorch': None}):
            MsProbe.config_init(mock_config)
            assert not MsProbe.enabled
        
        # Test save_configs when not enabled
        MsProbe.save_configs({})
        
        # Test save_data when not enabled
        MsProbe.save_data({})
        
        # Test need_debugger
        assert not MsProbe.need_debugger()
        
        # Test need_debugger_start
        assert not MsProbe.need_debugger_start("reference_compute_log_prob")
        
        # Test debugger_start when not enabled
        MsProbe.debugger_start()
        
        # Test debugger_stop when not enabled
        MsProbe.debugger_stop()
        
        # Test step when not enabled
        MsProbe.step()

    def test_is_multimodal(self):
        # Test default value
        assert not is_multimodal()
        
        # Test with environment variable set
        with patch.dict(os.environ, {'IS_MULTIMODAL': 'True'}):
            assert is_multimodal()
        
        # Test with environment variable set to false
        with patch.dict(os.environ, {'IS_MULTIMODAL': 'False'}):
            assert not is_multimodal()