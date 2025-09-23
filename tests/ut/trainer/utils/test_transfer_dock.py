# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import time
from unittest.mock import Mock, patch
import pytest
import torch
import numpy as np

from mindspeed_rl.trainer.utils.transfer_dock import (
    TransferDock,
    GRPOTransferDock,
    pad_experience,
    trans_input_to_experience,
    pack_experience_columns,
    unpack_pad_experience,
    put_prompts_experience
)


class TestTransferDock:
    def test_init(self):
        """Test TransferDock initialization"""
        td = TransferDock(
            prompts_num=10,
            n_samples_per_prompt=4,
            experience_columns=["prompts", "responses"],
            timeout=10,
            timeout_interval=1
        )
        
        assert td.prompts_num == 10
        assert td.n_samples_per_prompt == 4
        assert td.max_len == 40
        assert td.experience_columns == ["prompts", "responses"]
        assert td.timeout == 10
        assert td.timeout_interval == 1
        
        # Check data structures
        for col in td.experience_columns:
            assert len(td.experience_data[col]) == 40
            assert td.experience_data_status[col].shape == (40,)
            assert torch.all(td.experience_data_status[col] == 0)

    def test_put_valid_data(self):
        """Test putting valid data into TransferDock"""
        td = TransferDock(
            prompts_num=2,
            n_samples_per_prompt=2,
            experience_columns=["prompts", "responses"],
            timeout=10,
            timeout_interval=1
        )
        
        # Prepare test data
        prompts = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
        responses = [torch.tensor([10, 20]), torch.tensor([30, 40, 50])]
        indexes = [0, 2]
        
        # Put data
        td._put(["prompts", "responses"], [prompts, responses], indexes)
        
        # Verify data was stored correctly
        assert torch.equal(td.experience_data["prompts"][0], prompts[0])
        assert torch.equal(td.experience_data["prompts"][2], prompts[1])
        assert torch.equal(td.experience_data["responses"][0], responses[0])
        assert torch.equal(td.experience_data["responses"][2], responses[1])
        
        # Verify status was updated
        assert td.experience_data_status["prompts"][0] == 1
        assert td.experience_data_status["prompts"][2] == 1
        assert td.experience_data_status["responses"][0] == 1
        assert td.experience_data_status["responses"][2] == 1

    def test_put_invalid_column(self):
        """Test putting data to invalid column"""
        td = TransferDock(
            prompts_num=2,
            n_samples_per_prompt=2,
            experience_columns=["prompts", "responses"],
            timeout=10,
            timeout_interval=1
        )
        
        with pytest.raises(ValueError, match="invalid_column not in TD experience_column"):
            td._put(["invalid_column"], [[torch.tensor([1])]], [0])

    def test_put_invalid_index(self):
        """Test putting data with invalid index"""
        td = TransferDock(
            prompts_num=2,
            n_samples_per_prompt=2,
            experience_columns=["prompts"],
            timeout=10,
            timeout_interval=1
        )
        
        with pytest.raises(ValueError, match="exceeds the Transfer Dock range"):
            td._put(["prompts"], [[torch.tensor([1])]], [100])

    def test_get_data(self):
        """Test getting data from TransferDock"""
        td = TransferDock(
            prompts_num=2,
            n_samples_per_prompt=2,
            experience_columns=["prompts", "responses"],
            timeout=10,
            timeout_interval=1
        )
        
        # Prepare and put test data
        prompts = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
        responses = [torch.tensor([10, 20]), torch.tensor([30, 40, 50])]
        indexes = [0, 2]
        td._put(["prompts", "responses"], [prompts, responses], indexes)
        
        # Get data
        result = td._get(["prompts", "responses"], [0, 2])
        
        # Verify data was retrieved correctly
        assert len(result) == 2
        assert torch.equal(result[0][0], prompts[0])
        assert torch.equal(result[0][1], prompts[1])
        assert torch.equal(result[1][0], responses[0])
        assert torch.equal(result[1][1], responses[1])

    def test_get_empty_indexes(self):
        """Test getting data with empty indexes"""
        td = TransferDock(
            prompts_num=2,
            n_samples_per_prompt=2,
            experience_columns=["prompts"],
            timeout=10,
            timeout_interval=1
        )
        
        result = td._get(["prompts"], [])
        assert result == [[]]

    def test_clear_experience_data(self):
        """Test clearing experience data"""
        td = TransferDock(
            prompts_num=2,
            n_samples_per_prompt=2,
            experience_columns=["prompts", "responses"],
            timeout=10,
            timeout_interval=1
        )
        
        # Put some data
        prompts = [torch.tensor([1, 2, 3])]
        responses = [torch.tensor([10, 20])]
        td._put(["prompts", "responses"], [prompts, responses], [0])
        
        # Verify data exists
        assert td.experience_data_status["prompts"][0] == 1
        assert td.experience_data_status["responses"][0] == 1
        
        # Clear data
        td._clear_experience_data_and_status([0])
        
        # Verify data was cleared
        assert td.experience_data_status["prompts"][0] == 0
        assert td.experience_data_status["responses"][0] == 0
        assert td.experience_data["prompts"][0] is None
        assert td.experience_data["responses"][0] is None

    def test_clear_all_data(self):
        """Test clearing all experience data"""
        td = TransferDock(
            prompts_num=2,
            n_samples_per_prompt=2,
            experience_columns=["prompts", "responses"],
            timeout=10,
            timeout_interval=1
        )
        
        # Put some data
        prompts = [torch.tensor([1, 2, 3])]
        responses = [torch.tensor([10, 20])]
        td._put(["prompts", "responses"], [prompts, responses], [0])
        
        # Clear all data
        td._clear_experience_data_and_status()
        
        # Verify all data was cleared
        for col in td.experience_columns:
            assert torch.all(td.experience_data_status[col] == 0)
            assert all(item is None for item in td.experience_data[col])


class TestUtilityFunctions:
    def test_pad_experience(self):
        """Test pad_experience function"""
        experience_batch = {
            "prompts": [
                torch.tensor([1, 2, 3]),
                torch.tensor([4, 5]),
                torch.tensor([6, 7, 8, 9])
            ],
            "attention_mask": [
                torch.tensor([1, 1, 1]),
                torch.tensor([1, 1]),
                torch.tensor([1, 1, 1, 1])
            ]
        }
        
        result = pad_experience(experience_batch, pad_id=0, multiple=1)
        
        # Check shapes
        assert result["prompts"].shape == (3, 4)
        assert result["attention_mask"].shape == (3, 4)
        
        # Check values
        expected_prompts = torch.tensor([
            [1, 2, 3, 0],
            [4, 5, 0, 0],
            [6, 7, 8, 9]
        ])
        assert torch.equal(result["prompts"], expected_prompts)

    def test_trans_input_to_experience(self):
        """Test trans_input_to_experience function"""
        experience_dict = {
            "prompts": torch.tensor([[1, 2], [3, 4]]),
            "responses": torch.tensor([[5, 6], [7, 8]])
        }
        
        columns, experience = trans_input_to_experience(experience_dict)
        
        # Check results
        assert columns == ["prompts", "responses"]
        assert len(experience) == 2
        assert torch.equal(experience[0][0], torch.tensor([1, 2]))
        assert torch.equal(experience[0][1], torch.tensor([3, 4]))
        assert torch.equal(experience[1][0], torch.tensor([5, 6]))
        assert torch.equal(experience[1][1], torch.tensor([7, 8]))

    def test_pack_unpack_experience(self):
        """Test pack_experience_columns and unpack_pad_experience functions"""
        experience_dict = {
            "prompts": [
                torch.tensor([1, 2, 3]),
                torch.tensor([4, 5]),
                torch.tensor([6, 7, 8, 9])
            ],
            "attention_mask": [
                torch.tensor([1, 1, 1]),
                torch.tensor([1, 1]),
                torch.tensor([1, 1, 1, 1])
            ]
        }
        
        # Pack experience
        batch_data, batch_data_length = pack_experience_columns(
            "trainer", experience_dict, 3
        )
        
        # Unpack and pad
        result = unpack_pad_experience(
            batch_data, batch_data_length, pad_id=0, multiple=1
        )
        
        # Check results
        assert "prompts" in result
        assert "attention_mask" in result
        assert result["prompts"].shape == (3, 4)
        assert result["attention_mask"].shape == (3, 4)
