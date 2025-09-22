# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

from unittest.mock import MagicMock, patch, call
import sys
from types import ModuleType
import pytest

from mindspeed_rl.trainer.utils.parallel_state import (
    get_pipeline_model_parallel_rank,
    get_pipeline_model_parallel_src_rank,
    get_pipeline_model_parallel_group,
    is_pipeline_last_stage,
    get_tensor_model_parallel_rank,
    get_context_parallel_rank,
    get_tensor_model_parallel_src_rank,
    get_context_parallel_src_rank,
    get_tensor_model_parallel_group,
    get_context_parallel_group,
    get_model_parallel_group,
    get_tensor_and_context_parallel_rank,
    get_tensor_and_context_parallel_group
)

from tests.test_tools.dist_test import DistributedTest


class TestParallelState(DistributedTest):
    world_size = 1
    is_dist_test = False

    def setup_method(self):
        self.mock_mpu = MagicMock()
        
        self.mock_mpu.get_pipeline_model_parallel_rank.return_value = 0
        self.mock_mpu.get_pipeline_model_parallel_first_rank.return_value = 0
        self.mock_mpu.get_pipeline_model_parallel_group.return_value = "pipeline_group"
        self.mock_mpu.is_pipeline_last_stage.return_value = True
        self.mock_mpu.get_tensor_model_parallel_rank.return_value = 1
        self.mock_mpu.get_context_parallel_rank.return_value = 2
        self.mock_mpu.get_tensor_model_parallel_src_rank.return_value = 0
        self.mock_mpu.get_context_parallel_global_ranks.return_value = [0, 1]
        self.mock_mpu.get_context_parallel_group.return_value = "context_group"
        self.mock_mpu.get_model_parallel_group.return_value = "model_group"
        self.mock_mpu.get_tensor_and_context_parallel_rank.return_value = 3
        self.mock_mpu.get_tensor_and_context_parallel_group.return_value = "tensor_context_group"

    def test_get_pipeline_model_parallel_rank(self):
        result = get_pipeline_model_parallel_rank(self.mock_mpu, use_vllm=False)
        assert result == 0
        self.mock_mpu.get_pipeline_model_parallel_rank.assert_called_once()
        
        with patch("vllm.distributed.parallel_state") as mock_vpu:
            mock_vpu.get_pipeline_model_parallel_group.return_value.rank_in_group = 1
            result = get_pipeline_model_parallel_rank(self.mock_mpu, use_vllm=True)
            assert result == 1
            mock_vpu.get_pipeline_model_parallel_group.assert_called_once()

    def test_get_pipeline_model_parallel_src_rank(self):
        result = get_pipeline_model_parallel_src_rank(self.mock_mpu, use_vllm=False)
        assert result == 0
        self.mock_mpu.get_pipeline_model_parallel_first_rank.assert_called_once()
        
        with patch("vllm.distributed.parallel_state") as mock_vpu:
            mock_vpu.get_pipeline_model_parallel_group.return_value.first_rank = 0
            result = get_pipeline_model_parallel_src_rank(self.mock_mpu, use_vllm=True)
            assert result == 0
            mock_vpu.get_pipeline_model_parallel_group.assert_called_once()

    def test_get_pipeline_model_parallel_group(self):
        result = get_pipeline_model_parallel_group(self.mock_mpu, use_vllm=False)
        assert result == "pipeline_group"
        self.mock_mpu.get_pipeline_model_parallel_group.assert_called_once()
        
        with patch("vllm.distributed.parallel_state") as mock_vpu:
            mock_vpu.get_pipeline_model_parallel_group.return_value.device_group = "vllm_pipeline_group"
            result = get_pipeline_model_parallel_group(self.mock_mpu, use_vllm=True)
            assert result == "vllm_pipeline_group"
            mock_vpu.get_pipeline_model_parallel_group.assert_called_once()

    def test_is_pipeline_last_stage(self):
        result = is_pipeline_last_stage(self.mock_mpu, use_vllm=False)
        assert result is True
        self.mock_mpu.is_pipeline_last_stage.assert_called_once()
        
        with patch("vllm.distributed.parallel_state") as mock_vpu:
            mock_vpu.get_pipeline_model_parallel_group.return_value.is_last_rank = False
            result = is_pipeline_last_stage(self.mock_mpu, use_vllm=True)
            assert result is False
            mock_vpu.get_pipeline_model_parallel_group.assert_called_once()

    def test_get_tensor_model_parallel_rank(self):
        result = get_tensor_model_parallel_rank(self.mock_mpu, use_vllm=False)
        assert result == 1
        self.mock_mpu.get_tensor_model_parallel_rank.assert_called_once()
        
        with patch("vllm.distributed.parallel_state") as mock_vpu:
            mock_vpu.get_tensor_model_parallel_rank.return_value = 2
            result = get_tensor_model_parallel_rank(self.mock_mpu, use_vllm=True)
            assert result == 2
            mock_vpu.get_tensor_model_parallel_rank.assert_called_once()

    def test_get_tensor_model_parallel_src_rank(self):
        result = get_tensor_model_parallel_src_rank(self.mock_mpu, use_vllm=False)
        assert result == 0
        self.mock_mpu.get_tensor_model_parallel_src_rank.assert_called_once()
        
        with patch("vllm.distributed.parallel_state") as mock_vpu:
            mock_vpu.get_tensor_model_parallel_group.return_value.first_rank = 0
            result = get_tensor_model_parallel_src_rank(self.mock_mpu, use_vllm=True)
            assert result == 0
            mock_vpu.get_tensor_model_parallel_group.assert_called_once()

    def test_get_context_parallel_src_rank(self):
        result = get_context_parallel_src_rank(self.mock_mpu, use_vllm=False)
        assert result == 0
        self.mock_mpu.get_context_parallel_global_ranks.assert_called_once()
        
        with pytest.raises(NotImplementedError):
            get_context_parallel_src_rank(self.mock_mpu, use_vllm=True)

    def test_get_context_parallel_group(self):
        result = get_context_parallel_group(self.mock_mpu, use_vllm=False)
        assert result == "context_group"
        self.mock_mpu.get_context_parallel_group.assert_called_once()
        
        with pytest.raises(NotImplementedError):
            get_context_parallel_group(self.mock_mpu, use_vllm=True)

    def test_get_model_parallel_group(self):
        result = get_model_parallel_group(self.mock_mpu, use_vllm=False)
        assert result == "model_group"
        self.mock_mpu.get_model_parallel_group.assert_called_once()
        
        with patch("vllm.distributed.parallel_state") as mock_vpu:
            mock_vpu.get_tensor_model_parallel_group.return_value.device_group = "vllm_model_group"
            result = get_model_parallel_group(self.mock_mpu, use_vllm=True)
            assert result == "vllm_model_group"
            mock_vpu.get_tensor_model_parallel_group.assert_called_once()

    def test_get_tensor_and_context_parallel_rank(self):
        result = get_tensor_and_context_parallel_rank(self.mock_mpu, use_vllm=False)
        assert result == 3
        self.mock_mpu.get_tensor_and_context_parallel_rank.assert_called_once()
        
        with patch("vllm.distributed.parallel_state") as mock_vpu:
            mock_vpu.get_tensor_model_parallel_rank.return_value = 4
            result = get_tensor_and_context_parallel_rank(self.mock_mpu, use_vllm=True)
            assert result == 4
            mock_vpu.get_tensor_model_parallel_rank.assert_called_once()

    def test_get_tensor_and_context_parallel_group(self):
        result = get_tensor_and_context_parallel_group(self.mock_mpu, use_vllm=False)
        assert result == "tensor_context_group"
        self.mock_mpu.get_tensor_and_context_parallel_group.assert_called_once()
        
        with patch("vllm.distributed.parallel_state") as mock_vpu:
            mock_vpu.get_tensor_model_parallel_group.return_value.device_group = "vllm_tensor_context_group"
            result = get_tensor_and_context_parallel_group(self.mock_mpu, use_vllm=True)
            assert result == "vllm_tensor_context_group"
            mock_vpu.get_tensor_model_parallel_group.assert_called_once()

    def test_vllm_import_error_handling(self):
        original_vllm = sys.modules.get("vllm", None)
        sys.modules["vllm"] = None
        
        try:
            with pytest.raises(ImportError):
                with patch("vllm.distributed.parallel_state", side_effect=ImportError):
                    get_pipeline_model_parallel_rank(self.mock_mpu, use_vllm=True)
        finally:
            if original_vllm is not None:
                sys.modules["vllm"] = original_vllm
            else:
                del sys.modules["vllm"]

    def test_mpu_method_call_counts(self):
        get_pipeline_model_parallel_rank(self.mock_mpu, use_vllm=False)
        get_tensor_model_parallel_rank(self.mock_mpu, use_vllm=False)
        get_context_parallel_rank(self.mock_mpu, use_vllm=False)
        
        assert self.mock_mpu.get_pipeline_model_parallel_rank.call_count == 1
        assert self.mock_mpu.get_tensor_model_parallel_rank.call_count == 1
        assert self.mock_mpu.get_context_parallel_rank.call_count == 1

    def test_vllm_method_call_counts(self):
        with patch("vllm.distributed.parallel_state") as mock_vpu:
            mock_vpu.get_pipeline_model_parallel_group.return_value.rank_in_group = 1
            mock_vpu.get_tensor_model_parallel_rank.return_value = 2
            
            get_pipeline_model_parallel_rank(self.mock_mpu, use_vllm=True)
            get_tensor_model_parallel_rank(self.mock_mpu, use_vllm=True)
            
            mock_vpu.get_pipeline_model_parallel_group.assert_called_once()
            mock_vpu.get_tensor_model_parallel_rank.assert_called_once()
