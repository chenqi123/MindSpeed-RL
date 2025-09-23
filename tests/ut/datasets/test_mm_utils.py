# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import io
import math
from unittest.mock import Mock, patch, MagicMock
import pytest
import torch
import numpy as np
from PIL import Image

from mindspeed_rl.datasets.mm_utils import (
    get_processor,
    process_image,
    get_video_sample_frames,
    process_videos,
    pad_sequence_to_length,
    get_rope_index,
    tokenize_and_postprocess_data,
    compute_position_id_with_mask
)

from tests.test_tools.dist_test import DistributedTest


class TestMMUtils(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_get_processor_success(self):
        with patch('mindspeed_rl.datasets.mm_utils.AutoProcessor.from_pretrained') as mock_from_pretrained:
            mock_processor = Mock()
            mock_processor.__class__.__name__ = "Qwen2_5_VLProcessor"
            mock_from_pretrained.return_value = mock_processor
            
            result = get_processor("test_model_path")
            assert result == mock_processor
            mock_from_pretrained.assert_called_once_with("test_model_path")

    def test_get_processor_failure(self):
        with patch('mindspeed_rl.datasets.mm_utils.AutoProcessor.from_pretrained') as mock_from_pretrained:
            mock_from_pretrained.side_effect = Exception("Load failed")
            
            result = get_processor("test_model_path")
            assert result is None

    def test_process_image_from_dict(self):
        test_image = Image.new('RGB', (100, 100), color='red')
        img_byte_arr = io.BytesIO()
        test_image.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()
        
        result = process_image({"bytes": img_byte_arr}, 1000000, 1000)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"

    def test_process_image_from_bytes(self):
        test_image = Image.new('RGB', (100, 100), color='red')
        img_byte_arr = io.BytesIO()
        test_image.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()
        
        result = process_image(img_byte_arr, 1000000, 1000)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"

    def test_process_image_from_path(self, tmp_path):
        test_image = Image.new('RGB', (100, 100), color='red')
        test_path = tmp_path / "test_image.png"
        test_image.save(test_path)
        
        result = process_image(str(test_path), 1000000, 1000)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"

    def test_process_image_resize_large(self):
        test_image = Image.new('RGB', (2000, 2000), color='red')
        result = process_image(test_image, 1000000, 1000)
        assert result.width * result.height <= 1000000

    def test_process_image_resize_small(self):
        test_image = Image.new('RGB', (10, 10), color='red')
        result = process_image(test_image, 1000000, 10000)
        assert result.width * result.height >= 10000

    def test_process_image_convert_mode(self):
        test_image = Image.new('L', (100, 100), color=128)  # Grayscale
        result = process_image(test_image, 1000000, 1000)
        assert result.mode == "RGB"

    def test_get_video_sample_frames(self):
        mock_video_stream = Mock()
        mock_video_stream.frames = 100
        mock_video_stream.duration = 10.0
        mock_video_stream.time_base = 1.0
        
        kwargs = {
            "video_fps": 30.0,
            "video_maxlen": 50
        }
        
        result = get_video_sample_frames(mock_video_stream, **kwargs)
        expected = min(100, 50, 10.0 * 30.0)
        assert result == max(math.floor(expected), 1)

    def test_pad_sequence_to_length_right_pad(self):
        tensors = torch.tensor([[1, 2, 3]])
        result = pad_sequence_to_length(tensors, 5, 0, left_pad=False)
        expected = torch.tensor([[1, 2, 3, 0, 0]])
        assert torch.equal(result, expected)

    def test_pad_sequence_to_length_left_pad(self):
        tensors = torch.tensor([[1, 2, 3]])
        result = pad_sequence_to_length(tensors, 5, 0, left_pad=True)
        expected = torch.tensor([[0, 0, 1, 2, 3]])
        assert torch.equal(result, expected)

    def test_pad_sequence_to_length_no_pad(self):
        tensors = torch.tensor([[1, 2, 3, 4, 5]])
        result = pad_sequence_to_length(tensors, 5, 0, left_pad=False)
        expected = torch.tensor([[1, 2, 3, 4, 5]])
        assert torch.equal(result, expected)

    def mock_convert_tokens_to_ids(x):
        return {
            "<|image_pad|>": 100,
            "<|video_pad|>": 101,
            "<|vision_start|>": 102
        }[x]

    def test_get_rope_index_no_vision(self):
        mock_processor = Mock()
        mock_processor.image_processor.merge_size = 1
        mock_processor.tokenizer.convert_tokens_to_ids.side_effect = mock_convert_tokens_to_ids
        
        input_ids = torch.tensor([1, 2, 3, 4, 5])
        attention_mask = torch.tensor([1, 1, 1, 1, 1])
        
        result = get_rope_index(mock_processor, input_ids, attention_mask=attention_mask)
        
        expected = torch.arange(5).unsqueeze(0).expand(3, -1)
        assert torch.equal(result, expected)

    def test_get_rope_index_with_image_and_text(self):
        mock_processor = Mock()
        mock_processor.image_processor.merge_size = 1
        mock_processor.tokenizer.convert_tokens_to_ids.side_effect = mock_convert_tokens_to_ids

        input_ids = torch.tensor([102, 100, 1, 2])
        attention_mask = torch.tensor([1, 1, 1, 1])
        image_grid_thw = torch.tensor([[1, 1, 1]])
        
        result = get_rope_index(mock_processor, input_ids, image_grid_thw=image_grid_thw, attention_mask=attention_mask)
        
        assert result.shape == (3, 4)

    def mock_return_x(x, max_seq_len, pad_token_id, left_pad):
        return x

    def test_tokenize_and_postprocess_data_right_pad(self):
        mock_tokenizer = Mock()
        mock_tokenizer.return_tensors = "pt"
        mock_tokenizer.add_special_tokens = False
        
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]])
        }
        
        with patch('mindspeed_rl.datasets.mm_utils.pad_sequence_to_length') as mock_pad:
            mock_pad.side_effect = mock_return_x
            
            input_ids, attention_mask = tokenize_and_postprocess_data(
                "test prompt", mock_tokenizer, 5, 0, left_pad=False, truncation="error"
            )
            
            assert input_ids.shape[1] == 3
            assert attention_mask.shape[1] == 3

    def test_tokenize_and_postprocess_data_truncation_right(self):
        mock_tokenizer = Mock()
        mock_tokenizer.return_tensors = "pt"
        mock_tokenizer.add_special_tokens = False
        
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1]])
        }
        
        input_ids, attention_mask = tokenize_and_postprocess_data(
            "test prompt", mock_tokenizer, 5, 0, left_pad=False, truncation="right"
        )
        
        assert input_ids.shape[1] == 5
        assert attention_mask.shape[1] == 5
        assert torch.equal(input_ids, torch.tensor([[1, 2, 3, 4, 5]]))
        assert torch.equal(attention_mask, torch.tensor([[1, 1, 1, 1, 1]]))

    def test_tokenize_and_postprocess_data_truncation_left(self):
        mock_tokenizer = Mock()
        mock_tokenizer.return_tensors = "pt"
        mock_tokenizer.add_special_tokens = False
        
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1]])
        }
        
        input_ids, attention_mask = tokenize_and_postprocess_data(
            "test prompt", mock_tokenizer, 5, 0, left_pad=False, truncation="left"
        )
        
        assert input_ids.shape[1] == 5
        assert attention_mask.shape[1] == 5
        assert torch.equal(input_ids, torch.tensor([[2, 3, 4, 5, 6]]))
        assert torch.equal(attention_mask, torch.tensor([[1, 1, 1, 1, 1]]))

    def test_tokenize_and_postprocess_data_truncation_error(self):
        mock_tokenizer = Mock()
        mock_tokenizer.return_tensors = "pt"
        mock_tokenizer.add_special_tokens = False
        
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1]])
        }
        
        with pytest.raises(NotImplementedError):
            tokenize_and_postprocess_data(
                "test prompt", mock_tokenizer, 5, 0, left_pad=False, truncation="error"
            )

    def test_compute_position_id_with_mask_all_ones(self):
        mask = torch.tensor([[1, 1, 1, 1, 1]])
        result = compute_position_id_with_mask(mask)
        
        expected = torch.tensor([[0, 1, 2, 3, 4]])
        assert torch.equal(result, expected)

    def test_compute_position_id_with_mask_all_zeros(self):
        mask = torch.tensor([[0, 0, 0, 0, 0]])
        result = compute_position_id_with_mask(mask)
        
        expected = torch.tensor([[0, 0, 0, 0, 0]])
        assert torch.equal(result, expected)
