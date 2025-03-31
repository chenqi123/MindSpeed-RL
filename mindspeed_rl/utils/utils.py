# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import os
import sys

import time
import random
from typing import Dict, List, Tuple

import omegaconf
import numpy as np
import torch
import torch_npu
from torch import Tensor
from PIL import Image
import torchvision.transforms as transforms


def synchronize_time():
    """Synchronize training start time across all distributed processes."""
    cur_time = time.time()
    start_time_tensor = torch.tensor([cur_time], dtype=torch.float, device='cuda')
    torch.distributed.all_reduce(start_time_tensor, op=torch.distributed.ReduceOp.MIN)
    min_time = time.asctime(time.localtime(start_time_tensor.item()))
    return min_time


def generate_position_ids(input_ids: Tensor):
    position_ids_list = []
    for i in range(input_ids.size(0)):
        position_ids = list(range(input_ids.size(1)))
        position_ids_list.append(position_ids)
    return position_ids_list


def generate_mask(data_pad: Tensor, seq_lengths: Tensor):
    seq_masks = []
    max_length = data_pad.size(1)
    seq_lengths = seq_lengths.flatten().tolist()
    for seq_length in seq_lengths:
        seq_pad_length = max_length - seq_length
        seq_mask = torch.ones(max_length)
        if seq_pad_length > 0:
            seq_mask[-seq_pad_length:] = 0
        seq_masks.append(seq_mask.numpy().tolist())
    return torch.tensor(seq_masks, dtype=torch.int64)


def get_tune_attention_mask(attention_mask_1d, reset_attention_mask=True, tokenizer_padding_side="right"):
    """
    Generate the final attention mask based on the input parameters and attention mask.

    Args:
        reset_attention_mask: Indicating whether to reset the attention mask.
        tokenizer_padding_side: Indicating the padding direction of the tokenizer, which can be "left" or "right".
        attention_mask_1d: A 1D attention mask tensor.

    Returns:
        The final attention mask tensor.
    """
    micro_batch_size, seq_length = attention_mask_1d.size()
    if reset_attention_mask:
        att_mask_batch = micro_batch_size
    else:
        att_mask_batch = 1

    if tokenizer_padding_side == "left":
        attention_mask = torch.tril(
            torch.ones(seq_length, seq_length, device=attention_mask_1d.device, dtype=torch.bool)).view(1, 1,
                                                                                                        seq_length,
                                                                                                        seq_length)
        attention_mask_tran = attention_mask_1d.view(seq_length, 1, -1)
        attention_mask = attention_mask.masked_fill((attention_mask_tran < 0.5).view(-1, 1, 1, seq_length), value=0)
    else:
        attention_mask = torch.tril(torch.ones(
            (att_mask_batch, seq_length, seq_length), device=attention_mask_1d.device)).view(
            att_mask_batch, 1, seq_length, seq_length)
    attention_mask = attention_mask.masked_fill((attention_mask_1d < 0.5).view(-1, 1, 1, seq_length), value=0)
    attention_mask = (attention_mask < 0.5)
    return attention_mask


def append_to_dict(data: Dict, new_data: Dict):
    for key, val in new_data.items():
        if key not in data:
            data[key] = []
        data[key].append(val)


def num_floating_point_operations(args, batch_size):
    """
    Calculate the number of floating-point operations for a given model configuration and batch size.
    
    Args:
        args (object): An object containing various model configuration parameters, including:
            - kv_channels: The number of key-value channels in attention layers.
            - num_attention_heads: The number of attention heads in the model.
            - hidden_size: The dimensionality of the hidden layers.
            - num_layers: The number of hidden layers in the model.
            - seq_length: The length of input sequences.
            - group_query_attention: A boolean indicating whether to use group query attention.
            - num_experts: The number of experts in the Mixture of Experts (MoE) layer.
            - moe_router_topk: The number of top experts to route inputs to in MoE.
            - swiglu: A boolean indicating whether to use SwiGLU activation.
            - padded_vocab_size: The size of the padded vocabulary.
        batch_size (int): The number of samples processed in one batch.

    Returns:
        int: The total number of floating-point operations required for the model with the given configuration and batch size.
    """
    # Attention projection size.
    query_projection_size = args.kv_channels * args.num_attention_heads
    query_projection_to_hidden_size_ratio = query_projection_size / args.hidden_size
    # Group Query Attention.
    if not args.group_query_attention:
        args.num_query_groups = args.num_attention_heads
    # MoE.
    num_experts_routed_to = 1 if args.num_experts is None else args.moe_router_topk
    gated_linear_multiplier = 3 / 2 if args.swiglu else 1
    return (
            12
            * batch_size
            * args.seq_length
            * args.num_layers
            * args.hidden_size
            * args.hidden_size
            * (
                # Attention.
                    (
                            (
                                    1
                                    + (args.num_query_groups / args.num_attention_heads)
                                    + (args.seq_length / args.hidden_size)
                            ) * query_projection_to_hidden_size_ratio
                    )
                    # MLP.
                    + (
                            (args.ffn_hidden_size / args.hidden_size)
                            * num_experts_routed_to
                            * gated_linear_multiplier
                    )
                    # Logit.
                    + (args.padded_vocab_size / (2 * args.num_layers * args.hidden_size))
            )
    )


def get_batch_metrices_mean(metrics_list: List[Dict]) -> Dict[str, Tensor]:
    """
    Calculate the mean of each metric across a list of metric dictionaries.

    Args:
        metrics_list: A list of dictionaries, where each dictionary contains metrics as key-value pairs.

    Returns:
        metrics_mean: A dictionary where each key is a metric name and 
                      each value is the mean of that metric across all batches.
    """
    batch_metrics = {}
    for metrics in metrics_list:
        if metrics:
            append_to_dict(batch_metrics, metrics)
    metrics_mean = {key: torch.tensor(value).mean() for key, value in batch_metrics.items()}
    return metrics_mean


def metrics_post_processing(metrics) -> Dict[str, Tensor]:
    """
    Calculate the mean of each metric across a list of metric dictionaries.

    Args:
        metrics_list: A list of dictionaries, where each dictionary contains metrics as key-value pairs.

    Returns:
        metrics_mean: A dictionary where each key is a metric name and 
                      each value is the mean of that metric across all batches.
    """
    new_metrics = {}
    for key, value in metrics.metric.items():
        if "timing" in key:
            if isinstance(value, list):
                new_metrics[key] = metrics.compute_max(key, value) - metrics.compute_min(key, value)
            else:
                new_metrics[key] = value

        elif isinstance(value, list):
            new_metrics[key] = metrics.compute_mean(key, value)
        else:
            new_metrics[key] = value
    return new_metrics


def compute_tps(compute_kwargs, metrics_result, gbs, n_samples, time_all):
    
    actor_resource = compute_kwargs.get('actor_resource', {})
    reference_resource = compute_kwargs.get('reference_resource', {})
    reward_resource = compute_kwargs.get('reward_resource', None)

    actor_npus = actor_resource.get('num_npus', 0)
    reference_npus = reference_resource.get('num_npus', 0)
    reward_npus = reward_resource.get('num_npus', 0) if reward_resource is not None else 0

    world_size = actor_npus + reference_npus + reward_npus
    tps = (metrics_result['response_length/mean'] + metrics_result['prompt_length/mean']) * gbs * n_samples / world_size / time_all
    return tps


def seed_all(seed=1234):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    torch_npu.npu.manual_seed_all(seed)
    torch_npu.npu.manual_seed(seed)


def parse_args_from_config(config):
    # model configs
    # Parsing utils parameters.
    for key, value in config.items():  # config is transformed into a dict
        if isinstance(value, omegaconf.listconfig.ListConfig):
            sys.argv.append(f"--{key.replace('_', '-')}")
            for i in value:
                sys.argv.append(f"{i}")
        elif isinstance(value, bool):
            if value:
                sys.argv.append(f"--{key.replace('_', '-')}")
        elif value is None:
            continue
        else:
            sys.argv.append(f"--{key.replace('_', '-')}={value}")


def calculate_split_indices(tensor_shapes: Tensor) -> Tuple[List[int], List[int]]:
    """
    Calculate tensor sizes and split indices based on tensor shapes.
    
    Args:
        tensor_shapes: A tensor shape
    
    Returns:
        A tuple containing:
            - tensor_sizes: A list of total elements in each tensor
            - split_indices: A list of indices to split the flattened tensor
    """
    tensor_sizes = []
    for shape in tensor_shapes:
        size = shape[0] * shape[1] * shape[2]
        tensor_sizes.append(size.item())
    
    split_indices = [0]
    for size in tensor_sizes:
        split_indices.append(split_indices[-1] + size)
    
    return tensor_sizes, split_indices


def restore_images_from_tensors(flattened_tensors: Tensor, tensor_shapes: Tensor) -> List[Image.Image]:
    """
    Restore PIL images from tensor shapes and flattened tensors.
    
    Args:
        flattened_tensors: A list of flattened tensors, each representing a flattened image.
        tensor_shapes: A tensor of shape [num_images, 3] where each row contains [channels, height, width]
                      for each image.
       
    Returns:
        A list of PIL Image objects reconstructed from the flattened_tensors.
    """
    tensor_sizes, split_indices = calculate_split_indices(tensor_shapes)
    
    reconstructed_images = []
    to_pil = transforms.ToPILImage()
    
    flattened_tensors = flattened_tensors.squeeze(0)
    for i in range(len(tensor_sizes)):
        channels, height, width = tensor_shapes[i].tolist()
        
        start_idx = split_indices[i]
        end_idx = split_indices[i + 1]
        flat_tensor = flattened_tensors[start_idx:end_idx]
        
        reconstructed_tensor = flat_tensor.reshape(int(channels), int(height), int(width))
        reconstructed_image = to_pil(reconstructed_tensor)
        reconstructed_images.append(reconstructed_image)
    
    return reconstructed_images


def restore_pixel_values_from_flattend(flattened_tensors: Tensor, tensor_shapes: Tensor, n_samples_per_prompt: int) -> List[Tensor]:
    """
    Restore pixel_values from tensor shapes and flattened tensors.
    
    Args:
        flattened_tensors: A list of flattened tensors, each representing a flattened pixel_values.
        tensor_shapes: A tensor_shapes of original pixel_values
       
    Returns:
        reconstructed_pixel_values: A list of pixel_values reconstructed from the flattened_tensors.
        reconstructed_tensor_shapes: tensor_shapes repeat n at dim 0
    """
    tensor_sizes, split_indices = calculate_split_indices(tensor_shapes)
    
    reconstructed_pixel_values = []
    for i in range(len(tensor_sizes)):        
        start_idx = split_indices[i]
        end_idx = split_indices[i + 1]

        reconstructed_tensor = flattened_tensors[start_idx:end_idx, :]
        reconstructed_pixel_values.extend([reconstructed_tensor] * n_samples_per_prompt)
    
    reconstructed_tensor_shapes = tensor_shapes.repeat_interleave(repeats=n_samples_per_prompt, dim=0)
    
    return reconstructed_pixel_values, reconstructed_tensor_shapes


def multimodal_data_handler(batch_data: Dict[str, Tensor], n_samples_per_prompt: int) -> Dict[str, Tensor]:
    """
    Handles multimodal data by restoring images and pixel values from flattened tensors.

    Args:
        batch_data (Dict[str, Tensor]): A dictionary containing the batch data.
        n_samples_per_prompt (int): The number of samples per prompt.

    Returns:
        Dict[str, Tensor]: The processed batch data with restored images and pixel values."
    """
    image_keys = {"image", "image_shape"}
    pixel_values_keys = {"pixel_values", "image_grid_thw"}

    if image_keys.issubset(batch_data.keys()):
        batch_data["image"] = restore_images_from_tensors(batch_data["image"], batch_data["image_shape"])
    
    if pixel_values_keys.issubset(batch_data.keys()):
        batch_data["pixel_values"], batch_data["image_grid_thw"] = restore_pixel_values_from_flattend(batch_data["pixel_values"], 
                                                                                                       batch_data["image_grid_thw"], 
                                                                                                       n_samples_per_prompt)
    
    return batch_data
