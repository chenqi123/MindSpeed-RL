import importlib.util
from pathlib import Path

import torch
import pytest
from transformers.models.qwen2 import modeling_qwen2
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP, Qwen2RMSNorm
from unittest.mock import patch, MagicMock

from tests.test_tools.dist_test import DistributedTest
from verl_npu.transformers_npu.qwen2_patch import (
    apply_qwen2_patch,
    rms_norm_forward,
    silu_forward,
    fused_apply_rotary_pos_emb,
)


class TestQwen2Patch(DistributedTest):
    world_size = 1
    is_dist_test = False

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        self.original_mlp_forward = Qwen2MLP.forward
        self.original_rms_forward = Qwen2RMSNorm.forward

        yield
        Qwen2MLP.forward = self.original_mlp_forward
        Qwen2RMSNorm.forward = self.original_rms_forward

    def test_apply_qwen2_patch_replaces_all_methods(self):
        apply_qwen2_patch()

        assert Qwen2MLP.forward is silu_forward
        assert Qwen2RMSNorm.forward is rms_norm_forward
        assert modeling_qwen2.fused_apply_rotary_pos_emb is fused_apply_rotary_pos_emb

    def test_qwen2_rms_norm_forward_calls_npu_rms_norm_after_patch(self):
        apply_qwen2_patch()

        mock_output = (torch.randn(2, 4), torch.randn(2, 4))
        with patch("torch_npu.npu_rms_norm", return_value=mock_output) as mock_op:
            layer = Qwen2RMSNorm(hidden_size=4, eps=1e-6)
            x = torch.randn(2, 4)

            result = layer(x)

            mock_op.assert_called_once_with(
                x, layer.weight, epsilon=layer.variance_epsilon
            )
            assert torch.equal(result, mock_output[0])

    def test_qwen2_mlp_forward_calls_npu_swiglu_after_patch(self):
        apply_qwen2_patch()

        mock_swiglu_out = torch.randn(2, 8)
        with patch("torch_npu.npu_swiglu", return_value=mock_swiglu_out) as mock_op:
            config = MagicMock(hidden_size=4, intermediate_size=8, hidden_act="silu")
            layer = Qwen2MLP(config=config)
            layer.gate_proj = torch.nn.Linear(4, 8, bias=False)
            layer.up_proj = torch.nn.Linear(4, 8, bias=False)
            layer.down_proj = torch.nn.Linear(8, 4, bias=False)
            x = torch.randn(2, 4)

            result = layer(x)

            mock_op.assert_called_once()
            call_args = mock_op.call_args[0]
            assert isinstance(call_args[0], torch.Tensor)
            assert call_args[0].shape == (2, 16)
            assert isinstance(result, torch.Tensor)
            assert result.shape == (2, 4)

    def test_fused_apply_rotary_pos_emb_calls_npu_rotary_mul(self):
        apply_qwen2_patch()

        with patch("torch_npu.npu_rotary_mul") as mock_op:
            mock_op.return_value = torch.zeros(2, 4, 8)

            q = torch.randn(2, 4, 8).contiguous()
            k = torch.randn(2, 4, 8).contiguous()
            cos = torch.randn(8)
            sin = torch.randn(8)

            from transformers.models.qwen2.modeling_qwen2 import fused_apply_rotary_pos_emb
            q_out, k_out = fused_apply_rotary_pos_emb(q, k, cos, sin)

            assert mock_op.call_count == 2
            q_args = mock_op.call_args_list[0][0]
            k_args = mock_op.call_args_list[1][0]

            assert torch.equal(q_args[0], q)
            assert torch.equal(q_args[1], cos.unsqueeze(1))
            assert torch.equal(q_args[2], sin.unsqueeze(1))

            assert torch.equal(k_args[0], k)
            assert torch.equal(k_args[1], cos.unsqueeze(1))
            assert torch.equal(k_args[2], sin.unsqueeze(1))

    def test_apply_qwen2_patch_is_idempotent(self):
        apply_qwen2_patch()
        apply_qwen2_patch()

        assert Qwen2MLP.forward is silu_forward
        assert Qwen2RMSNorm.forward is rms_norm_forward
        assert modeling_qwen2.fused_apply_rotary_pos_emb is fused_apply_rotary_pos_emb
