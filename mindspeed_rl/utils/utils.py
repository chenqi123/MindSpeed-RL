from typing import Dict, List, Tuple, Union

import torch
from torch import Tensor
from vllm.distributed import parallel_state as vpu
from megatron.core import mpu
from megatron.training import get_args, get_tokenizer
from torch.nn.utils.rnn import pad_sequence
from torch.nn import functional as F
from megatron.training import get_tokenizer
from torch.utils.data import Dataset, DataLoader

def get_tune_attention_mask(attention_mask_1d):
    args = get_args()
    micro_batch_size, seq_length = attention_mask_1d.size()
    if args.reset_attention_mask:
        att_mask_batch = micro_batch_size
    else:
        att_mask_batch = 1

    if args.tokenizer_padding_side == "left":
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


def generate_position_ids_from_attention_mask(input_ids_list, prompts_ori_length, prompts_pad_length):
    """
    生成与 attention_mask 对应的 position_ids 列表。

    参数:
    input_ids_list (list of lists): 包含 input_ids 的列表，每个元素是一个列表。
    prompts_ori_length (list of lists): 包含 prompt_ori_length 的列表，每个元素是int。
    prompts_pad_length int: prompts_pad_length，int。

    返回:
    list of lists: 包含 position_ids 的列表，每个元素是一个列表。
    """
    position_ids_list = []
    for idx, input_ids in enumerate(input_ids_list):
        prompt_pad_length = prompts_pad_length - prompts_ori_length[idx]
        position_ids = [0] * prompt_pad_length + list(range(len(input_ids) - prompt_pad_length))
        position_ids_list.append(position_ids)

    return position_ids_list


def generate_attention_mask(input_ids_list, prompts_ori_length, prompts_pad_length, responses_ori_length,
                            responses_pad_length):
    """
    生成与 input_ids 对应的 attention_mask 列表。

    参数:
    input_ids_list (list of lists): 包含 input_ids 的列表，每个元素是一个列表。
    prompts_ori_length (list of lists): 包含 prompt_ori_length 的列表，每个元素是int。
    prompts_pad_length int: prompts_pad_length，int。
    responses_ori_length (list of lists): 包含 response_ori_length 的列表，每个元素是int。
    responses_pad_length int: responses_pad_length，int。

    返回:
    list of lists: 包含 attention_mask 的列表，每个元素是一个列表。
    """
    attention_mask_list = []

    for idx, input_ids in enumerate(input_ids_list):
        attention_mask = torch.ones_like(torch.tensor(input_ids))
        prompt_pad_length = prompts_pad_length - prompts_ori_length[idx]
        response_pad_length = responses_pad_length - responses_ori_length[idx]
        attention_mask[:prompt_pad_length] = 0
        if response_pad_length > 0:
            attention_mask[-response_pad_length:] = 0
        attention_mask_list.append(attention_mask.numpy().tolist())

    return attention_mask_list


def pad_to_tensor_dict(data, padding_side="right", pad_multi_of=16):
    max_length = torch.LongTensor([max(len(val) for val in data)]).cuda()
    max_length = max_length if max_length % pad_multi_of == 0 else (max_length // pad_multi_of + 1) * pad_multi_of
    torch.distributed.all_reduce(max_length, op=torch.distributed.ReduceOp.MAX)

    tokenizer = get_tokenizer()

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id else tokenizer.eos_token_id
    context_lengths = [len(val) if pad_id not in val else val.index(pad_id) + 1 for val in data]

    for i in range(len(data)):
        if context_lengths[i] < max_length:
            if padding_side == "right":
                data[i][:context_lengths[i] - 1].extend([pad_id] * (max_length - context_lengths[i]))
            else:
                data[i] = [pad_id] * (max_length - context_lengths[i]) + data[i]
    return context_lengths, max_length


def remove_padding_and_split_to_list(responses: torch.Tensor, pad_token_id: int) -> List[torch.Tensor]:
    
    tokenizer = get_tokenizer()
    output = []
    for i in range(responses.shape[0]):
        response = responses[i]
        nonzeros = torch.nonzero(response == pad_token_id, as_tuple=False)
        if len(nonzeros) != 0:
            first_pad_index = nonzeros[0][0]
        else:
            first_pad_index = len(response)
        if pad_token_id == tokenizer.eos_token_id:
            response = response[:first_pad_index+1]
        else:
            response = response[:first_pad_index]
        output.append(response)
    return output

def generate_position_ids(input_ids: Tensor):
    position_ids_list = []
    for i in range(input_ids.size(0)):
        position_ids = list(range(input_ids.size(1)))
        position_ids_list.append(position_ids)
    return position_ids_list

def generate_mask(data_pad:Tensor, seq_lengths: Tensor):
    seq_masks = []
    max_length = data_pad.size(1)
    seq_lengths = seq_lengths.flatten().tolist()
    for idx in range(len(seq_lengths)):
        # seq_mask = torch.ones(max_length)
        seq_pad_length = max_length - seq_lengths[idx]
        seq_mask = torch.ones(max_length)
        if seq_pad_length > 0:
            seq_mask[-seq_pad_length:] = 0
        seq_masks.append(seq_mask.numpy().tolist())
    return torch.tensor(seq_masks, dtype=torch.int64)

def vocab_parallel_log_softmax(logits):
    """
    Compute log softmax values for each sets of scores in vocab parallel.

    Args:
        logits (Tensor): Input logits.

    Returns:
        Tensor: Log softmax values.
    """
    # Step 1: Compute the local max value for numerical stability
    z_max = logits.max(dim=-1, keepdim=True).values

    # Step 2: Perform all-reduce to get the global max across all processes
    torch.distributed.all_reduce(
        z_max,
        op=torch.distributed.ReduceOp.MAX,
        group=mpu.get_tensor_model_parallel_group()
    )

    # Step 3: Compute the log(exp(x - z_max)) for local logits
    local_exp = torch.exp(logits - z_max)

    # Step 4: Compute local sum of exp(x - z_max)
    local_sum_exp = local_exp.sum(dim=-1, keepdim=True)

    # Step 5: Perform all-reduce to get the global sum of exp(x - z_max) across all processes
    torch.distributed.all_reduce(
        local_sum_exp,
        op=torch.distributed.ReduceOp.SUM,
        group=mpu.get_tensor_model_parallel_group()
    )

    # Step 6: Compute the log of the global sum of exp(x - z_max)
    log_sum_exp = local_sum_exp.log()

    # Step 7: Compute and return the log softmax values
    return logits - z_max - log_sum_exp


def compute_log_probs(
        logits: torch.Tensor,
        labels: torch.Tensor,
        ignore_index=-100,
        per_token=False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes the log probabilities of the given labels under the given logits.

    In the tensor parallelism case, it takes into account the vocab parallelism and
    performs the necessary adjustments to the labels and logits.

    Args:
        logits: The logits tensor.
        labels: The label tensor.
        ignore_index: The mark to mask prompt in input_ids.
        per_token: Set True if you want to get per_token_log_probs

    Returns:
        A tuple containing the log probabilities and the valid length.
    """
    if mpu.get_tensor_model_parallel_world_size() > 1:
        tp_vocab_size = logits.size(2)

        labels -= mpu.get_tensor_model_parallel_rank() * tp_vocab_size
        labels = labels.masked_fill(torch.logical_or(labels < 0, labels >= tp_vocab_size), 0)
        loss_mask = labels != 0

        per_token_log_probs = torch.gather(
            vocab_parallel_log_softmax(logits), dim=2, index=labels.unsqueeze(2)).squeeze(2) * loss_mask

        all_log_probs = per_token_log_probs.sum(-1)
        valid_length = loss_mask.sum(-1)

        torch.distributed.all_reduce(
            all_log_probs,
            op=torch.distributed.ReduceOp.SUM,
            group=mpu.get_tensor_model_parallel_group()
        )

        torch.distributed.all_reduce(
            valid_length,
            op=torch.distributed.ReduceOp.SUM,
            group=mpu.get_tensor_model_parallel_group()
        )

        if per_token:
            torch.distributed.all_reduce(
                per_token_log_probs,
                op=torch.distributed.ReduceOp.SUM,
                group=mpu.get_tensor_model_parallel_group()
            )

    else:
        label_pad_token_id = ignore_index
        loss_mask = labels != label_pad_token_id
        labels[labels == label_pad_token_id] = 0  # dummy token
        per_token_log_probs = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)
        per_token_log_probs = per_token_log_probs * loss_mask
        all_log_probs = per_token_log_probs.sum(-1)
        valid_length = loss_mask.sum(-1)

    if mpu.get_context_parallel_world_size() > 1:
        torch.distributed.all_reduce(
            valid_length,
            op=torch.distributed.ReduceOp.SUM,
            group=mpu.get_context_parallel_group()
        )

        torch.distributed.all_reduce(
            all_log_probs,
            op=torch.distributed.ReduceOp.SUM,
            group=mpu.get_context_parallel_group()
        )

        if per_token:
            torch.distributed.all_reduce(
                per_token_log_probs,
                op=torch.distributed.ReduceOp.SUM,
                group=mpu.get_context_parallel_group()
            )

    return all_log_probs, valid_length, per_token_log_probs


def append_to_dict(data: Dict, new_data: Dict):
    for key, val in new_data.items():
        if key not in data:
            data[key] = []
        data[key].append(val)


class DictDataset(Dataset):
    def __init__(self, data_dict, data_len):
        self.data_dict = data_dict
        self.data_len = data_len

    def __len__(self):
        return self.data_len

    def __getitem__(self, idx):
        res = {}
        for key, value in self.data_dict.items():
            res[key] = value[idx]
        return res


def trans_batch_to_dataload(batch, batch_length):
    batch_dataset = DictDataset(batch, batch_length)
    return DataLoader(batch_dataset, batch_size=batch_length, shuffle=False)  # shuffle一定是false，不然index序列对不上


def truncate_middle_and_pad(responses, input_tensor, truncate_lengths, pad_value=0.0):
    """
    input_tensor: Tensor of shape (mbs, seq_len, vocab_size)
    truncate_lengths: Tensor of shape (mbs, 2), where truncate_lengths[i, 0] is the start index to keep,
                      and truncate_lengths[i, 1] is the end index to keep (exclusive).
    pad_value: Value to use for padding (default is 0.0)
    """

    mbs, seq_len, vocab_size = input_tensor.shape

    # Ensure truncate_lengths is within valid range
    truncate_lengths = torch.clamp(truncate_lengths, 0, seq_len)

    # Calculate the new lengths after truncation
    new_lengths = truncate_lengths[:, 1] - truncate_lengths[:, 0]  # (mbs,)

    # Find the maximum length after truncation
    max_new_len = responses.shape[-1]

    # Initialize the output tensor with padding values
    output_tensor = torch.full((mbs, max_new_len, vocab_size), pad_value, dtype=input_tensor.dtype,
                               device=input_tensor.device)

    # Fill the output tensor with truncated values
    for i in range(mbs):
        start_idx = truncate_lengths[i, 0].item()  # Start index to keep
        end_idx = truncate_lengths[i, 1].item()  # End index to keep (exclusive)
        new_len = new_lengths[i].item()  # New length after truncation

        # Copy the middle part of the row to the output tensor
        output_tensor[i, :new_len] = input_tensor[i, start_idx:end_idx]

    return output_tensor

def padd_multiples(data_list:List[Tensor], pad_id:Union[float, int], multiple:int=1) -> Tensor:
    padded = pad_sequence(data_list, batch_first=True, padding_value=pad_id)
    max_len = padded.size(1)
    target_len = ((max_len + multiple - 1) // multiple) * multiple
    padded = F.pad(padded, (0, target_len - max_len), value=pad_id)

    return padded

def get_batch_metrices_mean(metrics_list:List[Dict]):
    batch_metrics = {}
    for metrics in metrics_list:
        if metrics:
            append_to_dict(batch_metrics, metrics)
    metrics_mean = {key: torch.tensor(value).mean() for key, value in batch_metrics.items()}
    return metrics_mean

def get_pipeline_model_parallel_rank(use_vllm=False):
    if use_vllm:
        return vpu.get_pipeline_model_parallel_group().rank_in_group
    else:
        return mpu.get_pipeline_model_parallel_rank()

def is_pipeline_last_stage(use_vllm=False):
    if use_vllm:
        return vpu.get_pipeline_model_parallel_group().is_last_rank
    else:
        return mpu.is_pipeline_last_stage()

def get_tensor_model_parallel_rank(use_vllm=False):
    if use_vllm:
        return vpu.get_tensor_model_parallel_rank()
    else:
        return mpu.get_tensor_model_parallel_rank()

def get_tensor_model_parallel_src_rank(use_vllm=False):
    if use_vllm:
        return vpu.get_tensor_model_parallel_group().first_rank
    else:
        return mpu.get_tensor_model_parallel_src_rank()

def get_tensor_model_parallel_group(use_vllm=False):
    if use_vllm:
        return vpu.get_tensor_model_parallel_group().device_group
    else:
        return mpu.get_tensor_model_parallel_group()
