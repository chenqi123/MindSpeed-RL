# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch
from PIL import Image

from mindspeed_rl.trainer.utils.mm_transfer_dock import (
    MMGRPOTransferDock,
    trans_mm_experience_to_output,
    calculate_split_indices,
    restore_images_from_tensors,
    restore_videos_from_tensors,
    restore_pixel_valaues_from_flattend,
    restore_split_data,
    restore_image_grid_thw,
    unpack_mm_experience
)

from tests.test_tools.dist_test import DistributedTest


class TestMMTransferDock(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_trans_mm_experience_to_output(self):
        # Test with labels
        experience = [[torch.tensor([1, 2, 3])]]
        columns = ['labels']
        result = trans_mm_experience_to_output(experience, columns)
        assert isinstance(result['labels'], list)
        assert torch.equal(result['labels'][0], torch.tensor([1, 2, 3]))
        
        # Test with image_num
        experience = [[5]]
        columns = ['image_num']
        result = trans_mm_experience_to_output(experience, columns)
        assert torch.equal(result['image_num'], torch.tensor([[5]]))
        
        # Test with multiple columns
        experience = [
            [torch.tensor([1, 2, 3])],
            [5]
        ]
        columns = ['labels', 'image_num']
        result = trans_mm_experience_to_output(experience, columns)
        assert isinstance(result['labels'], list)
        assert torch.equal(result['labels'][0], torch.tensor([1, 2, 3]))
        assert torch.equal(result['image_num'], torch.tensor([[5]]))

    def test_calculate_split_indices(self):
        # Test with tensor shapes
        tensor_shapes = torch.tensor([[2, 3], [4, 5]])
        tensor_sizes, split_indices = calculate_split_indices(tensor_shapes)
        assert tensor_sizes == [6, 20]
        assert split_indices == [0, 6, 26]
        
        # Test with list of tensors
        tensor_list = [torch.tensor([2, 3]), torch.tensor([4, 5])]
        tensor_sizes, split_indices = calculate_split_indices(tensor_list)
        assert tensor_sizes == [2, 3, 4, 5]
        assert split_indices == [0, 2, 5, 9, 14]

    def test_restore_images_from_tensors(self):
        # Create test images as tensors
        img1 = torch.randint(0, 255, (3, 32, 32), dtype=torch.uint8)
        img2 = torch.randint(0, 255, (3, 16, 16), dtype=torch.uint8)
        
        # Flatten and concatenate
        flattened = torch.cat([img1.flatten(), img2.flatten()]).float()
        flattened = flattened.unsqueeze(0)  # Add batch dim
        
        # Create shapes tensor
        shapes = torch.tensor([
            [3, 32, 32],
            [3, 16, 16]
        ])
        
        # Create image_num tensor
        image_num = torch.tensor([[2]])  # 2 images in this prompt
        
        # Restore images
        restored = restore_images_from_tensors(flattened, shapes, image_num)
        
        # Check results
        assert len(restored) == 1  # One prompt
        assert len(restored[0]) == 2  # Two images in the prompt
        assert all(isinstance(img, Image.Image) for img in restored[0])

    def test_restore_videos_from_tensors(self):
        # Create test video tensors
        video1 = torch.randn(10, 3, 32, 32)  # 10 frames, 3 channels, 32x32
        video2 = torch.randn(5, 3, 16, 16)   # 5 frames, 3 channels, 16x16
        
        # Flatten and concatenate
        flattened = torch.cat([video1.flatten(), video2.flatten()])
        flattened = flattened.unsqueeze(0)  # Add batch dim
        
        # Create shapes tensor
        shapes = torch.tensor([
            [10, 3, 32, 32],
            [5, 3, 16, 16]
        ])
        
        # Create video_num tensor
        video_num = torch.tensor([[2]])  # 2 videos in this prompt
        
        # Restore videos
        restored = restore_videos_from_tensors(flattened, shapes, video_num)
        
        # Check results
        assert len(restored) == 1  # One prompt
        assert len(restored[0]) == 2  # Two videos in the prompt
        assert all(isinstance(vid, torch.Tensor) for vid in restored[0])
        assert restored[0][0].shape == (10, 3, 32, 32)
        assert restored[0][1].shape == (5, 3, 16, 16)

    def test_restore_pixel_values_from_flattend(self):
        # Create test pixel values
        pixel1 = torch.randn(16, 768)  # 16 patches, 768 dim
        pixel2 = torch.randn(9, 768)   # 9 patches, 768 dim
        
        # Flatten and concatenate
        flattened = torch.cat([pixel1, pixel2])
        
        # Create shapes tensor
        shapes = torch.tensor([
            [16, 768],
            [9, 768]
        ])
        
        # Restore without image_num
        restored = restore_pixel_valaues_from_flattend(flattened, shapes)
        assert len(restored) == 2
        assert restored[0].shape == torch.Size([25, 768])
        assert restored[1].shape == torch.Size([0, 768])
        
        # Restore with image_num
        image_num = torch.tensor([[2]])  # 2 images in this prompt
        restored = restore_pixel_valaues_from_flattend(flattened, shapes, image_num)
        assert len(restored) == 1  # One prompt
        assert restored[0].shape == (25, 768)  # Concatenated patches (16+9)

    def test_restore_split_data(self):
        # Test data restoration
        data_tensor = torch.tensor([
            [1, 30, 40],
            [1, 20, 20],
            [1, 30, 40],
            [1, 20, 20]
        ])
        
        split_num = torch.tensor([[2, 2]])  # Two groups of two elements each
        
        restored = restore_split_data(data_tensor, split_num)
        
        assert len(restored) == 2
        assert len(restored[0]) == 2
        assert len(restored[1]) == 2
        assert torch.equal(restored[0][0], torch.tensor([1, 30, 40]))
        assert torch.equal(restored[0][1], torch.tensor([1, 20, 20]))

    def test_restore_image_grid_thw(self):
        # Test image grid restoration
        image_grid_thw = torch.tensor([
            [1, 30, 40],
            [1, 20, 20],
            [1, 30, 40],
            [1, 20, 20]
        ])
        
        image_num = torch.tensor([[2, 2]])  # Two images with 2 grids each
        
        restored = restore_image_grid_thw(image_grid_thw, image_num)
        
        assert len(restored) == 2
        assert len(restored[0]) == 2
        assert len(restored[1]) == 2
        assert torch.equal(restored[0][0], torch.tensor([1, 30, 40]))
        assert torch.equal(restored[0][1], torch.tensor([1, 20, 20]))

    def test_unpack_mm_experience(self):
        # Test with image data
        batch_data = {
            'image': torch.cat([torch.randn(3, 32, 32).flatten(), 
                               torch.randn(3, 16, 16).flatten()]).unsqueeze(0),
            'image_shape': torch.tensor([[3, 32, 32], [3, 16, 16]]),
            'image_num': torch.tensor([[2]]),
            'video': torch.randn(10, 3, 32, 32).flatten().unsqueeze(0),
            'video_shape': torch.tensor([[10, 3, 32, 32]]),
            'video_num': torch.tensor([[0]]),  # No videos
            'video_fps': torch.tensor([[30, 30]])  # Two fps values
        }
        
        result = unpack_mm_experience(batch_data)
        assert 'image' in result
        assert isinstance(result['image'], list)
        assert len(result['image']) == 1  # One prompt
        assert len(result['image'][0]) == 2  # Two images
        
        # Test with pixel values
        batch_data = {
            'pixel_values': torch.cat([torch.randn(16, 768), torch.randn(9, 768)]),
            'image_grid_thw': torch.tensor([[16, 768], [9, 768]]),
            'image_num': torch.tensor([[2]]),
            'video_num': torch.tensor([[0]])
        }
        
        result = unpack_mm_experience(batch_data)
        assert 'pixel_values' in result
        assert isinstance(result['pixel_values'], list)
        assert len(result['pixel_values']) == 1  # One prompt
        assert result['pixel_values'][0].shape[0] == 25  # 16+9 patches
