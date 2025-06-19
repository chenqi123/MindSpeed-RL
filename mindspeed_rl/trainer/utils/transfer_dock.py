# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
import copy
import time
import threading
from abc import ABC
from typing import List, Dict, Union, Tuple
from operator import itemgetter
import itertools
import copy

import ray
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from mindspeed_rl.utils.loggers import Loggers

logger = Loggers("transfer_dock")


class TimeoutException(Exception):
    """Custom Timeout Exception"""

    def __init__(self, message="TIMEOUT: Time Sleep Too Long"):
        super().__init__(message)


class DistributedMetadata:
    """
    get distributed data node information

    elements:
        data_node_rank          : distributed data node rank
        handler                 : data node ray handler
        consumer_columns        : consumer columns
        indexes                 : global indexes
        experience_offset       : experience offset
    """
    data_node_rank: int
    handler: ray.actor.ActorHandle
    consumer_columns: List[str]
    indexes: List[int]
    experience_offset: List[int]


class TransferDockConsumer(ABC):
    def __init__(self, consumer: str, consumer_columns: List[str], prompts_num: int, n_samples_per_prompt: int) -> None:
        self.prompts_num = prompts_num
        self.n_samples_per_prompt = n_samples_per_prompt
        self.max_len = prompts_num * n_samples_per_prompt
        self.consumer_id = consumer  # 消费者ID
        self.consumers_columns = consumer_columns  # 消费者需要的数据类型

        '''
        消费者数据状态表:
        例如: 'actor_logp' 消费者需要 ['prompts', 'responses']
        则consumers_data_status是一个 self.max_len x 3的矩阵表
        index 'prompts', 'responses', 'status' 包含最后一列是数据状态, 0 数据未ready 1 数据ready 2 数据被消费 
        0  1  0  0
        1  1  1  1
        2  1  1  2
        '''
        self.consumers_data_status = torch.zeros(self.max_len, len(consumer_columns) + 1, dtype=torch.int32)

    def get_ready_index(self, experience_count: int):
        # 跟之前的sample一致，挑选方式：1）顺序采样，完成break；2）sample；3）有条件挑选

        # 1) 顺序采样
        # 更新数据状态（此时只有一个进程）
        experience_index = []
        for index, index_data in enumerate(self.consumers_data_status):
            if index_data[-1] == 1:
                experience_index.append(index)
            elif index_data[-1] == 0 and index_data[:-1].sum().item() == self.consumers_data_status.shape[1] - 1:
                index_data[-1] = 1  # 更新数据状态为待消费
                experience_index.append(index)
            if len(experience_index) == experience_count:
                break

        if len(experience_index) < experience_count:
            return None

        self.consumers_data_status[experience_index, -1] = 2  # 满足条件的数据状态更新为已消费
        return experience_index

    def get_ready_index_n_samples(self, experience_count: int):
        hit_lines = []
        match_lines_count = experience_count // self.n_samples_per_prompt
        for line in range(0, len(self.consumers_data_status), self.n_samples_per_prompt):
            if self.consumers_data_status[line][-1] == 2:
                continue
            if self.consumers_data_status[line][-1] == 1:
                hit_lines.append(line)
            else:
                current_pair = self.consumers_data_status[line: line + self.n_samples_per_prompt, : -1]
                if torch.all(current_pair == 1):
                    self.consumers_data_status[line: line + self.n_samples_per_prompt, -1] = 1
                    hit_lines.append(line)
            if len(hit_lines) == match_lines_count:
                break

        if len(hit_lines) < match_lines_count:
            return None

        experience_index = []
        for line in hit_lines:
            self.consumers_data_status[line: line + self.n_samples_per_prompt, -1] = 2
            experience_index.extend(list(range(line, line + self.n_samples_per_prompt)))
        return experience_index

    def update_data_write_status(self, put_experience_columns: List[str], put_experience_index: List[int]):
        # 更新消费者的数据状态
        for i, column in enumerate(self.consumers_columns):
            if column in put_experience_columns:
                for index in put_experience_index:
                    # 消费者数据状态的写入(多进程高并发，写入位置不会互相影响)
                    self.consumers_data_status[index][i] = 1

    def ready_for_consume(self, indexes: List[int]) -> bool:
        """
        check all indexes is ready
        """
        for index in indexes:
            index_data = self.consumers_data_status[index]
            if index_data[-1] > 0:
                continue

            # not update status while in reading stage
            if index_data[:-1].sum().item() < self.consumers_data_status.shape[1] - 1:
                return False

        return True

    def update_consumers_data_status(self, indexes: List[int], column_idx: int, status: int):
        self.consumers_data_status[[indexes], column_idx] = status

    def all_consumed(self):
        """check all consumed

        Args:
        Returns:
            the last column all 2 return True, else False
        """
        return self.consumers_data_status[:, -1].sum() == 2 * self.max_len

    def clear(self):
        self.consumers_data_status = torch.zeros(self.max_len, len(self.consumers_columns) + 1, dtype=torch.int32)


@ray.remote(max_concurrency=16, num_cpus=16)
class TransferDockData:
    def __init__(
        self,
        max_len: int,
        data_node_rank: int,
        num_distribute_nodes: int,
        experience_columns: Union[List[str], None]
    ):
        self.max_len = max_len
        self.data_node_rank = data_node_rank
        self.num_distribute_nodes = num_distribute_nodes
        self.experience_columns = experience_columns \
            if experience_columns is not None else []
        self.experience_data = {
            key: [None for _ in range(self.max_len)] for key in self.experience_columns
        }

        self.all_td_managers = None

    def _convert_index_global_to_local(self, indexes: List[int]):
        return [index % (self.max_len // self.num_distribute_nodes)
                for index in indexes]

    def put_data(
        self,
        experience_columns: List[str],
        experience: List[List[Union[Tensor, List[Tensor]]]],
        experience_offset: List[int],
        indexes: List[int],
    ):
        """Put data into specified columns and rows.

        Args:
            experience_columns: Columns to put data in.
                ['prompts', 'attention_mask']
            experience: Data for the corresponding columns.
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
            experience_offset: experience offset
            indexes: Rows to put data in.
                [0, 1, 2, 4]
            manager_handler: ray manager handler

        Returns: None

        """
        # If experience_columns not in TD, raise ValueError
        for experience_column in experience_columns:
            if experience_column not in self.experience_columns:
                raise ValueError(f"Put data ERROR: {experience_column} not in TD")

        if indexes is None:
            raise ValueError(f"put experience ERROR: indexes is None")

        self._put_with_index(experience_columns, experience,
                             self._convert_index_global_to_local(indexes),
                             experience_offset)
        for manager_handler in self.all_td_managers:
            # ray.get(manager_handler.report_data_produce_status.remote(experience_columns, indexes))
            ray.get(manager_handler.report_data_produce_status.remote(experience_columns=experience_columns, indexes=indexes))

    def _put_with_index(
        self,
        experience_columns: List[str],
        experience: List[List[List[torch.Tensor]]],
        local_indexes: List[int],
        experience_offset: List[int]
    ):
        """Put data into specified columns and rows.

        Args:
            experience_columns: Columns to put data in.
            experience: Data for the corresponding columns.
            local_indexes: Local index to put data in
            experience_offset: experience offset

        Returns: None

        """
        for column_idx, single_column in enumerate(experience_columns):
            for local_index, offset in zip(local_indexes, experience_offset):
                # input can rewrite experience data in TD
                self.experience_data[single_column][local_index] = experience[column_idx][offset]

    def get_data(self, experience_columns: List[str], indexes: List[int]):
        """Get data based on row and column numbers.

        Args:
            experience_columns: Columns from which to get data.
                ['prompts', 'attention_mask']
            indexes: Rows to get data from.
                [0, 2]

        Returns: Data list.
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
        local_indexes = self._convert_index_global_to_local(indexes)
        experience = []
        for single_column in experience_columns:
            if len(local_indexes) == 1:
                experience.append([self.experience_data[single_column][local_indexes[0]]])
            else:
                experience.append(list(itemgetter(*local_indexes)(self.experience_data[single_column])))

        return experience


    def register_td_managers(self, td_managers_list):
        self.all_td_managers = td_managers_list


    def clear(self):
        """Clear local data.

        Returns: None

        """
        self.experience_data = {key: [None for _ in range(self.max_len)] for key in self.experience_columns}


class DistributedStorageNode:
    def __init__(
        self,
        max_len: int,
        data_node_rank: int,
        num_distribute_nodes: int,
        experience_columns: Union[List[str], None]
    ):
        self.data_node_rank = data_node_rank
        if max_len % num_distribute_nodes != 0:
            raise ValueError(f"max_len:{max_len} need to be divisible "
                             f"by num_distribute_nodes:{num_distribute_nodes}")

        self.handler = TransferDockData.remote(
            max_len=max_len,
            data_node_rank=data_node_rank,
            num_distribute_nodes=num_distribute_nodes,
            experience_columns=experience_columns
        )


class TransferDock(ABC):
    """
    TransferDock is a data structure class that serves as the base class for GRPOTransferDock,
    providing data storage and retrieval functions.
    """

    def __init__(
        self,
        prompts_num: int,
        n_samples_per_prompt: int,
        consumers_columns: Dict[str, List[str]],
        distribute_nodes=None
    ) -> None:
        """TransferDock initialize.

        Args:
            prompts_num: The number of prompts loaded from the dataset.
            n_samples_per_prompt: The number of responses for a prompt.
            consumers_columns: Data columns in TransferDock.
            distribute_nodes: Distribute nodes across multiple processes.
        """
        super().__init__()
        self.prompts_num = prompts_num
        self.n_samples_per_prompt = n_samples_per_prompt
        self.max_len = prompts_num * n_samples_per_prompt

        # 消费者每次消耗数据类型
        self.consumers_columns = consumers_columns
        # 消费者TD初始化
        self.consumers = {}

        for key, value in self.consumers_columns.items():
            self.consumers[key] = TransferDockConsumer(key, value, prompts_num, n_samples_per_prompt)

        # 采样状态锁，只能有一个dp线程进入选择ready的样本
        self.consumer_sampling_lock = {key: threading.Lock() for key in self.consumers_columns}

        self.distribute_nodes = distribute_nodes
        self.num_distribute_nodes = len(distribute_nodes)

    def _get_meta_info(self, indexes: List[int] = None, consumer: str = None) -> List[DistributedMetadata]:
        node_range = self.max_len // self.num_distribute_nodes
        node_set = set()
        metadata_list = []
        experience_offset = 0

        if not indexes:                                                                                                 ## TODO CHECK
            indexes = list(range(self.max_len))                                                                         ## TODO CHECK
        for index in indexes:
            data_node_rank = index // node_range
            if data_node_rank not in node_set:
                node_set.add(data_node_rank)
                metadata = DistributedMetadata()
                metadata.data_node_rank = data_node_rank
                metadata.handler = self.distribute_nodes[data_node_rank].handler
                metadata.consumer_columns = self.consumers_columns[consumer] if consumer else None
                metadata.indexes = []
                metadata.experience_offset = []
                metadata_list.append(metadata)
            metadata_list[-1].indexes.append(index)
            metadata_list[-1].experience_offset.append(experience_offset)
            experience_offset += 1

        return metadata_list

    def update_consumers_data_status(self, consumer: str, column_idx: int, indexes: List[int], status: int) -> None:
        self.consumers[consumer].update_consumers_data_status(indexes, column_idx, status)

    def get_consumers_columns(self):
        return self.consumers_columns

    def get_consumer_columns(self, consumer):
        return self.consumers[consumer].consumers_columns

    def get_metadata_on_reading(
        self,
        consumer: str,
        experience_count: int,
        order_preserving_flag: bool,
        indexes: List[int] = None,
        get_n_samples: bool = True
    ) -> Union[List[DistributedMetadata], None]:
        """input global indexes

        Args:
            consumer                : consumer column
            experience_count        : consume data size
            order_preserving_flag   : order preserving flag
            indexes                 : want to get indexes
            get_n_samples           : Whether to get n samples at the same time.

        Returns:
            node handler and local indexes

        """
        if indexes is not None:
            if order_preserving_flag and \
                    not self.consumers[consumer].ready_for_consume(indexes):
                return None

            # 先更新状态再取数据，更新消费者的数据状态为已消费
            if consumer != 'actor_partial_rollout':
                self.consumers[consumer].update_consumers_data_status(indexes, -1, 2)
            return self._get_meta_info(indexes, consumer)

        if experience_count > self.max_len:
            raise ValueError(f"TD max_len: {self.max_len} need >= experience_count: {experience_count}")

        if consumer != "actor_partial_rollout" and self.max_len % experience_count != 0:
            raise ValueError(f"TD max_len:{self.max_len} need be divisible by experience_count: {experience_count}")

        # 根据消费者状态取ready的数据
        if get_n_samples:
            if experience_count % self.n_samples_per_prompt != 0:
                raise ValueError(f"get_n_samples need experience_count:{experience_count} "
                                 f"must be divisible by n_samples_per_prompt: {self.n_samples_per_prompt}")
            indexes = self.get_ready_index_n_samples(consumer, experience_count)
        else:
            indexes = self.get_ready_index(consumer, experience_count)
        if not indexes:
            return None
        return self._get_meta_info(indexes, consumer)

    def get_ready_index(self, consumer: str, experience_count: int) -> List[int]:

        with self.consumer_sampling_lock[consumer]:
            sampled_indexes = self.consumers[consumer].get_ready_index(experience_count)

        return sampled_indexes

    def get_ready_index_n_samples(self, consumer: str, experience_count: int) -> List[int]:

        with self.consumer_sampling_lock[consumer]:
            sampled_indexes = self.consumers[consumer].get_ready_index_n_samples(experience_count)

        return sampled_indexes

    def get_metadata_on_writing(self, indexes: List[int]) \
            -> List[DistributedMetadata]:
        if indexes is None:
            raise ValueError(f"put experience ERROR: indexes is None")
        return self._get_meta_info(indexes)

    def get_all_metadata(self, consumer: str = None):
        return self._get_meta_info(consumer=consumer)


    def report_data_produce_status(self, experience_columns: List[str], indexes: List[int]):
        """report put data status

        Args:
            experience_columns: Columns from which to get data.
            indexes: Rows from which to get data.

        """
        for _, td_consumer in self.consumers.items():
            td_consumer.update_data_write_status(experience_columns, indexes)

    def get_experience_len(self):
        """Get the maximum length of data in TransferDock.

        Returns: The maximum length of data.

        """
        return self.max_len

    def all_consumed(self, consumer: str):
        """If consumer has consumed all data in TransferDock.

        Args:
            consumer:
        """
        return self.consumers[consumer].all_consumed()

    def get_consumer_status(self, consumer: str):
        """Get consumer status.

        Returns: Consumer status dict.

        """
        return self.consumers[consumer].consumers_data_status

    def clear(self):
        """Reset consumer status.Clear data and data status in TransferDock.

        Returns: None
        """
        for key in self.consumers_columns.keys():
            self.consumers[key].clear()
        refs = []
        for node in self.distribute_nodes:
            refs.append(node.handler.clear.remote())
        ray.get(refs)


@ray.remote(max_concurrency=100, num_cpus=10)
class TransferDockManager(TransferDock):
    def __init__(
        self,
        consumers_list: Union[str, List[str]],
        consumers_columns: Dict[str, List[str]],
        prompts_num: int,
        n_samples_per_prompt: int,
        distribute_data_nodes=None,
    ) -> None:

        manager_consumers_columns = {}
        for key in consumers_list:
            if key in consumers_columns:
                manager_consumers_columns.update({key: consumers_columns[key]})
            else:
                raise ValueError(f"consumer stage {key} is not in consumers_columns")

        super().__init__(prompts_num, n_samples_per_prompt, manager_consumers_columns, distribute_data_nodes)


def pad_experience(
    experience_batch: Dict[str, List[Tensor]],
    pad_id: int,
    multiple: int = 1,
):
    """ Pad dict data.

    Args:
        experience_batch: Dict
            {
                'prompts': [ tensor([1, 1, 1, 1]), 
                             tensor([2, 2, 2, 2]),
                             tensor([3, 3, 3, 3]), 
                             tensor([4, 4, 4, 4])], 
                'attention_mask': [ tensor([1]), 
                                    tensor([2, 2]), 
                                    tensor([3, 3, 3]), 
                                    tensor([4, 4, 4, 4])], 
            }
        pad_id: Pad token.
            0.0
        multiple: The multiple of TP to pad.
            1

    Returns: Merged and padded data dict.
        {
            "prompts": tensor(
                [[1, 1, 1, 1],
                [2, 2, 2, 2],
                [3, 3, 3, 3],
                [4, 4, 4, 4]]),
            "attention_mask": tensor(
                [[1, 0, 0, 0],
                [2, 2, 0, 0],
                [3, 3, 3, 0],
                [4, 4, 4, 4]]),
        }

    """
    def pad_multiples(data_list: List[Tensor], pad_id: Union[float, int], multiple: int = 1) -> Tensor:
        """Pad method for data list.

        Args:
            data_list: Data list.
            pad_id: Pad token.
            multiple: The multiple of TP to pad.

        Returns: Padded tensor.

        """
        padded = pad_sequence(data_list, batch_first=True, padding_value=pad_id)
        max_len = padded.size(1)
        target_len = ((max_len + multiple - 1) // multiple) * multiple
        padded = F.pad(padded, (0, target_len - max_len), value=pad_id)
        return padded

    batch = {}
    if not experience_batch:
        raise ValueError("ERROR: when pad, get an empty experience_batch")
    else:
        for experience_column, experience in experience_batch.items():
            if experience_column in ["prompt_length", "response_length"]:
                padded = torch.cat(experience).reshape(-1, 1)
            elif experience[0].is_floating_point():
                padded = pad_multiples(experience, pad_id=0.0, multiple=multiple)
            else:
                padded = pad_multiples(experience, pad_id=pad_id, multiple=multiple)

            batch[experience_column] = padded

    return batch


def trans_input_to_experience(experience_dict: Dict[str, Union[Tensor, List[Tensor]]]):
    """Split data dict into columns and data list.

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
        num_responses: The number of data to put in each row.
            2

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
                tensor([1)],
                tensor([2, 2]),
                tensor([3, 3, 3]),
                tensor([4, 4, 4, 4])
            ]
        ]

    """
    experience_columns = []
    experience_list = []
    for key, value in experience_dict.items():
        if value is not None:
            experience_columns.append(key)
            if isinstance(value, Tensor):
                if value.dtype == torch.int64:
                    value = value.to(torch.int32)
                value = list(torch.unbind(value, dim=0))
            elif isinstance(value, List):
                value = [val.to(torch.int32) if val.dtype == torch.int64 else val for val in value]
            else:
                raise ValueError(f"value type {type(value)} not supported")
            experience_list.append(value)

    return experience_columns, experience_list


def get_experience(
    manager_handler: ray.actor.ActorHandle,
    consumer: str,
    consume_batch_size: int,
    order_preserving_flag: bool = False,
    indexes: List[int] = None,
    get_n_samples: bool = True
) -> Union[Tuple[Dict[str, Tensor], List[int]], Tuple[None, None]]:
    """Get padded experience data from GRPOTransferDock.

    Args:
        manager_handler: manager ray handler
        consumer: GRPO task stage to get in.
        consume_batch_size: consume data size
        order_preserving_flag: order preserving flag
        indexes: Rows from which to get data.
                 if is None, make sure order_preserving_flag is False
        pad_id: Pad token.
        multiple: The multiple of TP to pad.
        get_n_samples: Whether to get n samples at the same time.

    Returns: Data dict and row numbers.
    """
    if indexes is None and order_preserving_flag:
        raise ValueError(f"get experience ERROR: indexes is None and order_preserving_flag is True")

    metadata_list = ray.get(manager_handler.get_metadata_on_reading.
                            remote(consumer, consume_batch_size, order_preserving_flag, indexes, get_n_samples))
    if metadata_list is None:
        time.sleep(0.1)
        return None, None

    indexes = list(itertools.chain.from_iterable(
        [metadata.indexes for metadata in metadata_list])) \
        if indexes is None else indexes
    refs = [metadata.handler.get_data.remote(metadata.consumer_columns, metadata.indexes)
            for metadata in metadata_list]
    ray_results = ray.get(refs)

    experience = [sum((sub[sub_idx] for sub in ray_results), [])
                  for sub_idx in range(len(ray_results[0]))]

    experience_batch = {}
    experience_columns = metadata_list[0].consumer_columns
    for i, ec in enumerate(experience_columns):
        experience_batch[ec] = experience[i]

    return experience_batch, indexes


def put_experience(
    manager_handler: ray.actor.ActorHandle,
    data_dict: Dict[str, Union[Tensor, List[Tensor]]],
    indexes: List[int]
) -> None:
    """Put data into specified columns and rows.

    Args:
        manager_handler: manager ray handler
        data_dict: Data dict to put in TransferDock.
        indexes: Rows to put data in.

    Returns: None

    """
    experience_columns, experience = trans_input_to_experience(data_dict)

    metadata_list = ray.get(manager_handler.get_metadata_on_writing.remote(indexes))
    if metadata_list is None:
        logger.warning("put experience return None.")
        return

    ray.get([metadata.handler.put_data.remote(
        experience_columns, experience, metadata.experience_offset, metadata.indexes)
        for metadata in metadata_list])


def put_prompts(
    manager_handler: ray.actor.ActorHandle,
    batch: Dict[str, Tensor],
    n_samples_per_prompt: int,
    dataset_additional_keys: List[str]
):
    """Put data into specified columns and rows.

    Args:
        manager_handler: manager ray handler
        batch: Batch datas from original dataloader.
        n_samples_per_prompt: The number of samples generated per prompt.
        dataset_additional_keys: The additional experience types from the dataset.

    Returns: None

    """
    prompts = batch['prompts']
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

    indexes = [i for i in range(len(prompt_length))]
    data_dict = dict({'prompt_length': prompt_length, 'prompts': prompts}, **add_vals)
    put_experience(manager_handler, data_dict, indexes)


def pack_experience_columns(experience_dict, experience_count):
    """ 
    Compress experiences by packing tensors into ONE.
    from experience_dict
        {
            'prompts': [ tensor([1, 1, 1]), 
                            tensor([2, 2, 2, 2]),
                            tensor([3, 3, 3]), 
                            tensor([4, 4, 4, 4])], 
            'attention_mask': [ tensor([1]), 
                                tensor([2, 2]), 
                                tensor([3, 3, 3]), 
                                tensor([4, 4, 4, 4])], 
        }
    To batch_data
        {
            'prompts': tensor([1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4]),
            'attention_mask': tensor([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
        }
        batch_data_length
        {
            'prompts': tensor([3, 4, 3, 4]), 
            'attention_mask': tensor([1, 2, 3, 4])
        }
    """

    if not experience_dict:
        raise ValueError(f"ERROR: when pack, get an empty experience_dict")

    batch_data = {}
    batch_data_length = {}

    for key, value in experience_dict.items():
        if len(value) != experience_count:
            raise ValueError(f"ERROR: when pack, experience '{key}' number does not match experience_count")
        packed_experience = []
        data_length = []
        for i in range(experience_count):
            packed_experience.extend(value[i].tolist())
            data_length.append(len(value[i]))

        batch_data[key] = torch.tensor(packed_experience, dtype=value[0].dtype)
        batch_data_length[key] = torch.tensor(data_length, dtype=torch.int32)

    return batch_data, batch_data_length


def unpack_pad_experience(batch_data, batch_data_length, pad_id, multiple):
    """
    1. restore the received experience dict
    2. pad the tensor (consider the requirement of multiple)
    from batch_data
        {
            'prompts': tensor([1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4]),
            'attention_mask': tensor([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
        }
        batch_data_length
        {
            'prompts': tensor([3, 4, 3, 4]),
            'attention_mask': tensor([1, 2, 3, 4])
        }
    To padded_batch_data (multiple=2)
        {
            "prompts": tensor(
                [[1, 1, 1, -1, -1, -1, -1, -1],
                [2, 2, 2, 2, -1, -1, -1, -1],
                [3, 3, 3, -1, -1, -1, -1, -1],
                [4, 4, 4, 4, -1, -1, -1, -1]]),
            "attention_mask": tensor(
                [[1, -1, -1, -1, -1, -1, -1, -1],
                [2, 2, -1, -1, -1, -1, -1, -1],
                [3, 3, 3, -1, -1, -1, -1, -1],
                [4, 4, 4, 4, -1, -1, -1, -1]]),
        }
    """
    if not batch_data:
        raise ValueError(f"ERROR: empty batch_data")

    if set(batch_data.keys()) != set(batch_data_length.keys()):
        raise ValueError(f"ERROR: when unpack, keys from batch_data and batch_data_length dictionaries do not match")

    data_device = batch_data[list(batch_data.keys())[0]].device

    padded_batch_data = {}
    for key, length_list in batch_data_length.items():
        if key in ['prompt_length', 'response_length']:
            padded_batch_data[key] = batch_data[key].view(-1, 1)
            continue
        data = batch_data[key]
        data_dtype = batch_data[key].dtype

        lengths = length_list.to(data_device)

        # 计算最大长度
        max_row_len = torch.max(lengths).item()
        if multiple > 1:
            max_row_len = ((max_row_len + multiple - 1) // multiple) * multiple

        # 预分配张量
        if data[0].is_floating_point():
            padded_tensor = torch.full((len(lengths), max_row_len), 0.0,
                                       dtype=data_dtype, device=data_device)
        else:
            padded_tensor = torch.full((len(lengths), max_row_len), pad_id,
                                       dtype=data_dtype, device=data_device)

        # 向量化填充
        cum_length = torch.cat([torch.tensor([0], device=data_device
                                             ), torch.cumsum(lengths, 0)])

        for i, _ in enumerate(lengths):
            seq_len = lengths[i]
            padded_tensor[i, :seq_len] = data[cum_length[i]:cum_length[i + 1]]
        padded_batch_data[key] = padded_tensor

    return padded_batch_data


