import importlib.util
from pathlib import Path

import pytest
import torch
import transformers
from transformers.integrations import npu_flash_attention as orig_npu_fa_module
from transformers.modeling_flash_attention_utils import _prepare_from_posids as orig_prepare_from_posids
from unittest.mock import patch

from tests.test_tools.dist_test import DistributedTest
from verl_npu.transformers_npu.npu_flash_attention_patch import (
    apply_npu_flash_attention_patch,
    index_first_axis,
    pad_input,
    unpad_input,
    _prepare_from_posids,
)


class TestNPUFlashAttentionPatch(DistributedTest):
    world_size = 1
    is_dist_test = False

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        self.original_attrs = {}
        attrs_to_save = ['index_first_axis', 'pad_input', 'unpad_input', 'rearrange']
        for attr in attrs_to_save:
            self.original_attrs[attr] = getattr(orig_npu_fa_module, attr, None)

        self.original_prepare = orig_prepare_from_posids

        yield

        for attr, original_value in self.original_attrs.items():
            module = orig_npu_fa_module
            if hasattr(module, attr):
                if original_value is not None:
                    setattr(module, attr, original_value)
                else:
                    delattr(module, attr)

        transformers.modeling_flash_attention_utils._prepare_from_posids = self.original_prepare

    def test_apply_npu_flash_attention_patch_replaces_all_functions(self):
        apply_npu_flash_attention_patch()

        # index_first_axis = _npu_patch_module.index_first_axis
        # pad_input = _npu_patch_module.pad_input
        # unpad_input = _npu_patch_module.unpad_input
        # _prepare_from_posids = _npu_patch_module._prepare_from_posids

        assert transformers.integrations.npu_flash_attention.index_first_axis is index_first_axis
        assert transformers.integrations.npu_flash_attention.pad_input is pad_input
        assert transformers.integrations.npu_flash_attention.unpad_input is unpad_input
        assert transformers.modeling_flash_attention_utils._prepare_from_posids is _prepare_from_posids

    def test_unpad_input_calls_index_first_axis_after_patch(self):
        apply_npu_flash_attention_patch()

        mock_indices = torch.tensor([0, 1, 3, 4, 7])
        mock_hidden_states = torch.randn(2, 4, 8)

        with patch("verl_npu.transformers_npu.npu_flash_attention_patch.index_first_axis") as mock_op:
            mock_op.return_value = torch.randn(3, 8)
            attention_mask = torch.tensor([[1, 1, 0, 1], [1, 0, 0, 1]], dtype=torch.int32)

            unpad_input = transformers.integrations.npu_flash_attention.unpad_input
            _, indices, cu_seqlens, max_seqlen, seqused = unpad_input(mock_hidden_states, attention_mask)

            mock_op.assert_called_once()
            args, kwargs = mock_op.call_args
            assert torch.equal(args[1], mock_indices)
            assert args[0].shape == (8, 8)
            assert args[0].shape[0] == mock_hidden_states.shape[0] * mock_hidden_states.shape[1]

    def test_pad_input_calls_index_put_first_axis_after_patch(self):
        apply_npu_flash_attention_patch()

        total_nnz = 5
        hidden_size = 4
        batch, seqlen = 2, 4

        values = torch.randn(total_nnz, hidden_size)
        indices = torch.tensor([0, 2, 5, 6, 7])

        with patch("verl_npu.transformers_npu.npu_flash_attention_patch.index_put_first_axis") as mock_op:
            mock_op.return_value = torch.zeros(batch * seqlen, hidden_size)

            pad_input = transformers.integrations.npu_flash_attention.pad_input
            result = pad_input(values, indices, batch, seqlen)

            mock_op.assert_called_once_with(values, indices, batch * seqlen)
            assert isinstance(result, torch.Tensor)
            assert result.shape == (2, 4, 4)

    def test_prepare_from_posids_is_replaced_and_used(self):
        apply_npu_flash_attention_patch()

        query = torch.randn(2, 8, 16, 64)
        key = torch.randn(2, 16, 16, 64)
        value = torch.randn(2, 16, 16, 64)
        position_ids = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0]])

        with patch("verl_npu.transformers_npu.npu_flash_attention_patch.prepare_fa_kwargs_from_position_ids") as mock_fa:
            mock_fa.return_value = ((torch.tensor([0, 4, 6]), torch.tensor([0, 8, 16])), (4, 8))

            _prepare_from_posids = transformers.modeling_flash_attention_utils._prepare_from_posids
            q_out, k_out, v_out, (cu_q, cu_k), (max_q, max_k) = _prepare_from_posids(query, key, value, position_ids, 8)

            mock_fa.assert_called_once_with(position_ids, is_packed_sequence=False)
            assert q_out.shape[0] == 16
            assert k_out.shape[0] == 32
            assert cu_q.tolist() == [0, 4, 6]
            assert max_q == 4

    def test_patch_is_idempotent(self):
        apply_npu_flash_attention_patch()
        apply_npu_flash_attention_patch()

        # index_first_axis = _npu_patch_module.index_first_axis
        # pad_input = _npu_patch_module.pad_input
        # unpad_input = _npu_patch_module.unpad_input
        # _prepare_from_posids = _npu_patch_module._prepare_from_posids

        assert transformers.integrations.npu_flash_attention.index_first_axis is index_first_axis
        assert transformers.integrations.npu_flash_attention.pad_input is pad_input
        assert transformers.integrations.npu_flash_attention.unpad_input is unpad_input
        assert transformers.modeling_flash_attention_utils._prepare_from_posids is _prepare_from_posids
