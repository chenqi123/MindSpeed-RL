import copy
import struct
import heapq
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from mindspeed_rl.utils.pad_process import padding_dict_to_tensor_dict
import torch
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F


def get_no_pad_length(
        prompts: torch.Tensor,
        pad_id: Optional[int] = None
) -> List[torch.Tensor]:
    """
    Compute the actual (unpadded) length of each prompt in the batch.

    Args:
        prompts: Tensor of shape (batch_size, seq_len).
        pad_id: Optional padding token ID. If provided, lengths are computed
                up to the first occurrence of pad_id; otherwise full length.

    Returns:
        A list of 1D tensor containing the length (number of non-pad tokens) of the corresponding prompt.
    """
    lengths: List[torch.Tensor] = []
    batch_size, seq_len = prompts.size()

    for i in range(batch_size):
        tokens = prompts[i]
        if pad_id is not None:
            # find first pad token
            pads = torch.nonzero(tokens == pad_id, as_tuple=False)
            if pads.numel() > 0:
                length = pads[0].item()
            else:
                length = seq_len
        else:
            length = seq_len

        lengths.append(torch.tensor([length]))

    return lengths


def pad_data_dict(
        experience_batch: Dict[str, List[torch.Tensor]],
        pad_id: Union[int, float],
        multiple: int = 1,
        pad_pairs: List[Tuple[str, Union[str, int], str]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Pad sequences in a dict according to specified rules.

    Args:
        experience_batch:
            A dict mapping column names to lists of 1D Tensors.
        pad_id:
            The padding value to use (e.g. 0 or 0.0). For floating-point sequences, the padding value is fixed at 0.0.
        multiple:
            When using default padding, extend length to the nearest multiple of this.
        pad_pairs:
            List of (column_name, length_spec, pad_side) to pad/truncate.
            - length_spec: str (name of a length column) or int (fixed target length)
           - pad_side: "left_pad" or "right_pad"

    Returns:
        A dict mapping each column to a 2D Tensor. Columns in
        special_pad are padded or truncated to that length; the
        others are padded to the batch's longest sequence length.
    """

    # NOTE: Only columns specified in pad_pairs will be padded/truncated.
    def _pack_with_side(
            data_list: List[torch.Tensor],
            pad_value: Union[int, float],
            target_len: int,
            pad_side: str,
    ) -> torch.Tensor:
        """Create (B, target_len) with left/right padding and truncation."""
        if pad_side not in ("left_pad", "right_pad"):
            raise ValueError(f"pad_side must be 'left_pad' or 'right_pad', got {pad_side!r}.")
        bsz = len(data_list)
        dtype = data_list[0].dtype
        device = data_list[0].device
        out = torch.full((bsz, target_len), pad_value, dtype=dtype, device=device)
        left = (pad_side == "left_pad")
        for i, t in enumerate(data_list):
            t = t.view(-1)
            L = min(int(t.numel()), int(target_len))
            if left:
                out[i, target_len - L: target_len] = t[-L:]
            else:
                out[i, :L] = t[:L]
        return out

    def pad_or_truncate_fixed(
            data_list: List[torch.Tensor],
            pad_value: Union[int, float],
            target_len: int,
            pad_side: str,
    ) -> torch.Tensor:
        """Pad or truncate each sequence to exactly target_len (respects pad_side)."""
        return _pack_with_side(data_list, pad_value, int(target_len), pad_side)

    if not experience_batch:
        raise ValueError("experience_batch must not be empty")

    pad_cfg = {}
    if pad_pairs:
        # Normalize pad_pairs to a dict: {col: (length_spec, pad_side)}
        for item in pad_pairs:
            if not (isinstance(item, tuple) and len(item) == 3):
                raise ValueError("Each item in pad_pairs must be a (column, length_spec, pad_side) tuple.")
            col, length_spec, pad_side = item
            pad_cfg[col] = (length_spec, pad_side)

    output: Dict[str, Union[torch.Tensor, List[torch.Tensor]]] = {}
    for col, seqs in experience_batch.items():
        pad_val = 0.0 if seqs[0].is_floating_point() else pad_id

        if col in pad_cfg:
            length_spec, pad_side = pad_cfg[col]
            if isinstance(length_spec, int):
                target_len = int(length_spec)
            elif isinstance(length_spec, str):
                if length_spec not in experience_batch:
                    raise KeyError(f"Length column '{length_spec}' not found in experience_batch")
                lens_src = experience_batch[length_spec]
                if isinstance(lens_src, list):
                    lengths = [int(x.item()) if isinstance(x, torch.Tensor) else int(x) for x in lens_src]
                elif isinstance(lens_src, torch.Tensor):
                    lengths = [int(v) for v in lens_src.view(-1).tolist()]
                else:
                    raise TypeError(
                        f"Length column must be a Tensor or list of Tensors/ints, got {type(lens_src).__name__}."
                    )
                target_len = int(max(lengths)) if lengths else 0
            else:
                raise TypeError("length_spec must be an int or a str (length column name).")
            output[col] = pad_or_truncate_fixed(seqs, pad_val, target_len, pad_side)
        else:
            # Leave untouched if not specified in pad_pairs.
            output[col] = seqs

    return output


def unpad_data_dict(
        data_dict: Dict[str, Union[torch.Tensor, List[torch.Tensor]]],
        unpad_pairs: List[Tuple[str, str, str]] = None,
) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
    """
    Unpad specified 2D tensors or lists of 1D Tensors by truncating each entry to its original length on CPU.

    Args:
        data_dict: mapping from column names to padded 2D Tensors or lists of 1D Tensors.
        unpad_pairs: list of (column_name, length_column_name, pad_side) triplets indicating which
            fields to unpad. `pad_side` must be "left_pad" or "right_pad" and specifies which side
            the padding is on (truncation occurs from the opposite side).

    Returns:
        A new dict with specified columns replaced by unpadded 1D Tensor lists.

    """

    def truncate_rows(data, index_tensor, pad_side: str):
        # Validate pad_side and derive direction.
        if pad_side not in ("left_pad", "right_pad"):
            raise ValueError(f"pad_side must be 'left_pad' or 'right_pad', got {pad_side!r}.")
        left_pad = (pad_side == "left_pad")
        if isinstance(index_tensor, list):
            lengths = [int(x.item()) if isinstance(x, torch.Tensor) else int(x) for x in index_tensor]
        elif isinstance(index_tensor, torch.Tensor):
            lengths = index_tensor.view(-1).tolist()
        else:
            raise TypeError(
                f"Length column must be a Tensor or list of Tensors/ints, got {type(index_tensor).__name__}."
            )
        if isinstance(data, list):
            truncated = []
            for exp, trunc_idx in zip(data, lengths):
                row = exp[-trunc_idx:] if left_pad else exp[:trunc_idx]
                truncated.append(row)
            return truncated

        truncated = []
        for i, L in enumerate(lengths):
            row = data[i, -L:] if left_pad else data[i, :L]
            truncated.append(row)
        return truncated

    if data_dict is None or unpad_pairs is None:
        return data_dict or {}

    result = {k: v for k, v in data_dict.items()}
    for item in unpad_pairs:
        if not (isinstance(item, tuple) and len(item) == 3):
            raise ValueError("Each item in unpad_pairs must be a (column, length_column, pad_side) tuple.")
        column, length_column, pad_side = item
        if column not in result:
            raise KeyError(f"Column '{column}' not found in data_dict for unpadding.")
        if length_column not in result:
            raise KeyError(f"Length column '{length_column}' not found in data_dict for unpadding.")
        lengths = result[length_column]
        result[column] = truncate_rows(result[column], lengths, pad_side)

    return result


def trans_data_dict_to_experience(
        experience_dict: Dict[str, Union[torch.Tensor, List[torch.Tensor]]]
) -> Tuple[List[str], List[List[torch.Tensor]]]:
    """
    Split data dict into columns and data list. int64->int32

    Args:
        experience_dict: Data dict.
            {
                "prompts": tensor(
                    [[1, 1, 1, 1],
                    [2, 2, 2, 2],
                    [3, 3, 3, 3],
                    [4, 4, 4, 4]]),
                "attention_mask": [
                    tensor([1]),
                    tensor([2, 2]),
                    tensor([3, 3, 3]),
                    tensor([4, 4, 4, 4])]
            }

    Returns: Columns and data list.
        ['prompts', 'attention_mask']
        [
            [
                tensor([1, 1, 1, 1]),
                tensor([2, 2, 2, 2]),
                tensor([3, 3, 3, 3]),
                tensor([4, 4, 4, 4])
            ],
            [
                tensor([1]),
                tensor([2, 2]),
                tensor([3, 3, 3]),
                tensor([4, 4, 4, 4])
            ]
        ]

    """
    # TODO check原TD的这个函数为什么强行int64转32？
    experience_columns = []
    experience_list = []
    for key, value in experience_dict.items():
        if value is not None:
            experience_columns.append(key)
            if isinstance(value, torch.Tensor):
                if value.dtype == torch.int64:
                    value = value.to(torch.int32)
                value = list(torch.unbind(value, dim=0))
            elif isinstance(value, List):
                value = [val.to(torch.int32) if val.dtype == torch.int64 else val for val in value]
            else:
                raise ValueError(f"value type {type(value)} not supported")
            experience_list.append(value)

    return experience_columns, experience_list


# A mapping from torch.dtype to a unique integer ID
DTYPE_TO_ID: Dict[str, int] = {
    'torch.float32': 0, 'torch.float64': 1, 'torch.int32': 2,
    'torch.int64': 3, 'torch.uint8': 4, 'torch.int8': 5,
    'torch.int16': 6, 'torch.bool': 10, 'torch.float16': 11,
}
# A reverse mapping from the integer ID back to the torch.dtype object
ID_TO_DTYPE: Dict[int, torch.dtype] = {
    0: torch.float32, 1: torch.float64, 2: torch.int32,
    3: torch.int64, 4: torch.uint8, 5: torch.int8,
    6: torch.int16, 10: torch.bool, 11: torch.float16,
}


def serialize_tensor_lists(data: List[List[torch.Tensor]]) -> bytes:
    """
    Serializes a List[List[torch.Tensor]] into bytes.

    Assumptions:
    - Tensors within a sub-list must have the same dtype.
    - Tensors are 1D-tensor

    Format: [Header Length (8B)] [Binary Metadata] [Raw Data Payload]
    注: 相比纯C的单拷贝实现会多一次拷贝, 两次拷贝分别发生在.tobyte()和b''.join(). 出于第一性原则, 在此处成为性能瓶颈后再考虑换为纯C实现。
    """
    # _t_start = time.time()
    header_chunks = []
    data_chunks = []  # Temporarily stores the bytes of each tensor

    # 1. Prepare metadata and data chunks
    header_chunks.append(struct.pack('>I', len(data)))
    for sub_list in data:
        if not sub_list:
            # Handle empty sub-lists
            header_chunks.append(struct.pack('>BI', DTYPE_TO_ID['torch.float32'], 0))
            continue

        first_tensor = sub_list[0]
        dtype_str = str(first_tensor.dtype)

        # Ensure the dtype is in our mapping table
        if dtype_str not in DTYPE_TO_ID:
            raise TypeError(f"Unsupported dtype: {dtype_str}. Please add it to the DTYPE_TO_ID map.")

        dtype_id = DTYPE_TO_ID[dtype_str]
        num_tensors = len(sub_list)

        header_chunks.append(struct.pack('>BI', dtype_id, num_tensors))

        lengths = []
        for tensor in sub_list:
            # First copy: from Tensor memory to an independent bytes object
            data_chunks.append(tensor.cpu().numpy().tobytes())
            lengths.append(len(tensor))

        header_chunks.append(struct.pack(f'>{num_tensors}I', *lengths))

    # 2. Aggregate metadata and data
    header_bytes = b''.join(header_chunks)

    # Second copy: merge all independent data chunks into one large payload.
    # This step is handled by the highly optimized C implementation of b''.join() and is very fast.
    payload_bytes = b''.join(data_chunks)

    # 3. Assemble the final message
    header_len_bytes = struct.pack('>Q', len(header_bytes))

    _result = header_len_bytes + header_bytes + payload_bytes
    # print(f"[serialize_tensor_lists] Elapsed: {time.time() - _t_start:.6f} s")
    return _result


def deserialize_tensor_lists(serialized_data: bytes) -> List[List[torch.Tensor]]:
    """
    The corresponding pure Python deserialization function.
    """
    # _t_start = time.time()
    # 1. Unpack the metadata header
    header_len = struct.unpack('>Q', serialized_data[:8])[0]
    header_end = 8 + header_len
    header_bytes = serialized_data[8:header_end]
    payload_bytes = serialized_data[header_end:]

    header_offset = 0
    payload_offset = 0
    result_list = []

    num_sub_lists = struct.unpack('>I', header_bytes[header_offset: header_offset + 4])[0]
    header_offset += 4

    # 2. Reconstruct Tensors from the payload according to the metadata
    for _ in range(num_sub_lists):
        dtype_id, num_tensors = struct.unpack('>BI', header_bytes[header_offset: header_offset + 5])
        header_offset += 5

        new_sub_list = []
        if num_tensors > 0:
            torch_dtype = ID_TO_DTYPE[dtype_id]
            numpy_dtype = np.dtype(str(torch_dtype).replace('torch.', ''))
            item_size = numpy_dtype.itemsize

            lengths_unpack_size = num_tensors * 4
            lengths = struct.unpack(f'>{num_tensors}I',
                                    header_bytes[header_offset: header_offset + lengths_unpack_size])
            header_offset += lengths_unpack_size

            for length in lengths:
                num_bytes = length * item_size
                tensor_bytes = payload_bytes[payload_offset: payload_offset + num_bytes]

                tensor = torch.tensor(np.frombuffer(tensor_bytes, dtype=numpy_dtype))
                new_sub_list.append(tensor)
                payload_offset += num_bytes

        result_list.append(new_sub_list)

    # print(f"[deserialize_tensor_lists] Elapsed: {time.time() - _t_start:.6f} s")
    return result_list


def print_data_dict_full(data_dict):
    """Print every tensor/list-of-tensors in a dict without truncation."""
    torch.set_printoptions(threshold=10_000_000, edgeitems=256, linewidth=500)
    for k, v in data_dict.items():
        if(k == "prompts"):
            print(f"\n== {k} ==")
            if isinstance(v, torch.Tensor):
                print(v)
            elif isinstance(v, list):
                for i, t in enumerate(v):
                    print(f"[{i}]")
                    print(t if isinstance(t, torch.Tensor) else t)
            else:
                print(v)
    torch.set_printoptions(profile="default")


def get_seqlen_balanced_partitions(seqlen_list: List[int], k_partitions: int, equal_size: bool):
    """get order of seq lengths to make partitions balanced, this is
        used in balancing sum of seq length across dp ranks and micro batches
    Parameters:
        seqlen_list (List[int]):
            seq lengths of each items
        k_partitions (int):
            resulting number of partitions
        equal_size (bool):
            if True, number of items in each partitions must be equal.
            if False, only consider balancing the sum, each partition can have
            variable number of items
    Returns:
        partitions (List[List[int]]):
            return k_partitions list containing the index of items.
    """
    if k_partitions > len(seqlen_list):
        raise ValueError(f"number of items:[{len(seqlen_list)}] < k_partitions:[{k_partitions}]")

    def _check_and_sort_partitions(partitions):
        seen_idx = set()
        sorted_partitions = [None] * k_partitions
        for i, partition in enumerate(partitions):
            for idx in partition:
                seen_idx.add(idx)
            sorted_partitions[i] = sorted(partition)
        return sorted_partitions

    partitions = heapq_partition(seqlen_list=seqlen_list, k_partitions=k_partitions, equal_size=equal_size)
    return _check_and_sort_partitions(partitions)

def heapq_partition(seqlen_list: List[int], k_partitions: int, equal_size: bool):
    equal_part_num = len(seqlen_list) // k_partitions

    sorted_seqlen = sorted([(seqlen, i) for i, seqlen in enumerate(seqlen_list)], reverse=True)

    # Initialize the heap: each group maintains [current sum, number of elements, group index, elements in the group]
    groups = [[0, 0, i, []] for i in range(k_partitions)]
    heapq.heapify(groups)

    partitions = []
    for seqlen, i in sorted_seqlen:
        current_group = heapq.heappop(groups)
        current_group[3].append(i)
        current_group[0] += seqlen
        current_group[1] += 1
        if equal_size:
            if current_group[1] < equal_part_num:
                heapq.heappush(groups, current_group)
            else:
                partitions.append(current_group[3])
        else:
            heapq.heappush(groups, current_group)

    partitions.extend([group[3] for group in groups])

    if equal_size:
        for i, partition in enumerate(partitions):
            if len(partition) * k_partitions != len(seqlen_list):
                raise ValueError(f"Partition {i} has {len(partition)} items, expected {len(seqlen_list) // k_partitions}")
    return partitions

def prepare_prompts_experience(
        batch: Dict[str, torch.Tensor], n_samples_per_prompt, dataset_additional_keys: List[str] = None, indexes=None, add_another_batch=False,
):
    """Prepare prompts experiences to put into TD.

    Args:
        batch: Batch datas from original dataloader.
        n_samples_per_prompt: n_samples_per_prompt
        dataset_additional_keys: The additional experience types from the dataset.
        indexes: Batch datas indexes.
    Returns: TensorDict

    """

    prompts = batch["prompts"]
    prompt_length = []
    for prompt in prompts:
        for _ in range(n_samples_per_prompt):
            prompt_length.append(torch.tensor([len(prompt)]))

    prompts_data = prompts
    prompts = []
    for prompt in prompts_data:
        for _ in range(n_samples_per_prompt):
            prompts.append(copy.deepcopy(prompt))

    add_vals = {}
    for add_keys in dataset_additional_keys:
        if add_keys in batch.keys():
            values = []
            for value in batch[add_keys]:
                for _ in range(n_samples_per_prompt):
                    values.append(value)
            add_vals[add_keys] = values
    prompt_nums = len(prompt_length)
    if add_another_batch:
        indexes = [prompt_nums + i for i in range(prompt_nums)]
    elif indexes is None:
        indexes = [i for i in range(len(prompt_length))]

    data_dict = dict(
        {"prompt_length": prompt_length, "prompts": prompts}, **add_vals
    )
    return padding_dict_to_tensor_dict(data_dict), indexes