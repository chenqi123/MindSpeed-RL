# coding=utf-8
# Copyright (c) 2020; NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Optional, Any, Tuple, List, Dict

import numpy as np
import omegaconf

from mindspeed_rl.datasets.indexed_dataset import get_packed_indexed_dataset
from mindspeed_rl.datasets.blended_dataset import BlendedDataset
from mindspeed_rl.utils.loggers import Loggers

logger = Loggers('build_train_valid_test_datasets')


def build_train_valid_test_datasets(
        data_prefix: str,
        splits_string: str,
        seq_length: int,
        train_valid_test_num_samples: Tuple,
        dataset_cls: Any,
        tokenizer: Any = None,
        parallel_state: Any = None,
        full_shuffle_instruction_dataset: bool = False,
        no_shuffle: bool = False,
        reset_position_ids: bool = False,
        prompt_type: str = None,
        prompt_type_path: str = None,
        seed: int = 42,
        extra_param: Optional[Any] = None
):
    """
    Build train, valid, and test datasets.

    Args:
        data_prefix: path+prefix for data
        splits_string: split for train,valid,test data, i.e. 80,10,10
        seq_length: sequence length used for training
        train_valid_test_num_samples: a triplet for samples, i.e. (3840, 5120, 1280)
        dataset_cls: An class implemented based on BaseDataset
        tokenizer: tokenizer by get_tokenizer
        parallel_state: megatron parallel state
        full_shuffle_instruction_dataset: full shuffle for all index
        no_shuffle: do not use shuffle index
        reset_position_ids: support for TND Training
        prompt_type: for instruction training, model related
        prompt_type_path: the path to templates.json
        seed: random seed
        extra_param: param for dataset
    """

    logger.info(' > datasets target sizes (minimum size):')
    logger.info('    train:      {}'.format(train_valid_test_num_samples[0]))
    logger.info('    validation: {}'.format(train_valid_test_num_samples[1]))
    logger.info('    test:       {}'.format(train_valid_test_num_samples[2]))


    # Only Support Single dataset.
    all_train_datasets, all_valid_datasets, all_test_datasets = _build_train_valid_test_datasets(
        data_prefix=data_prefix,
        splits_string=splits_string,
        seq_length=seq_length,
        train_valid_test_num_samples=train_valid_test_num_samples,
        tokenizer=tokenizer,
        dataset_cls=dataset_cls,
        parallel_state=parallel_state,
        full_shuffle_instruction_dataset=full_shuffle_instruction_dataset,
        reset_position_ids=reset_position_ids,
        no_shuffle=no_shuffle,
        prompt_type=prompt_type,
        prompt_type_path=prompt_type_path,
        seed=seed,
        extra_param=extra_param
    )

    return all_train_datasets, all_valid_datasets, all_test_datasets


def _build_train_valid_test_datasets(
        data_prefix,
        splits_string,
        seq_length: int,
        train_valid_test_num_samples,
        tokenizer=None,
        dataset_cls=None,
        parallel_state=None,
        full_shuffle_instruction_dataset=None,
        no_shuffle=False,
        reset_position_ids=None,
        prompt_type=None,
        prompt_type_path=None,
        seed=None,
        extra_param=None
):
    """Build train, valid, and test datasets."""

    # 设置默认数据集类，保持向后兼容
    if dataset_cls is None:
        raise ValueError("dataset_cls must be provided.")

    if isinstance(data_prefix, list):
        data_prefix = data_prefix[0]

    # Target indexed dataset.
    packed_indexed_dataset = get_packed_indexed_dataset(data_prefix=data_prefix,
                                                          filter_length=getattr(extra_param, 'max_prompt_length', None),
                                                          is_pairwise_dataset=extra_param.is_pairwise_dataset)

    total_num_of_documents = len(list(packed_indexed_dataset.datasets.values())[0])
    splits = get_train_valid_test_split_(splits_string, total_num_of_documents)
    logger.info(' > dataset split:')

    logger.info("     train:   document indices in [{}, {}) total"
                " of {} documents".format(splits[0], splits[1], splits[1] - splits[0]))
    logger.info("     validation:   document indices in [{}, {}) total"
                " of {} documents".format(splits[1], splits[2], splits[2] - splits[1]))
    logger.info("     test:   document indices in [{}, {}) total"
                " of {} documents".format(splits[2], splits[3], splits[3] - splits[2]))

    def build_dataset(index, name):
        dataset = None
        if splits[index + 1] > splits[index]:
            documents = np.arange(start=splits[index], stop=splits[index + 1], dtype=np.int32)
            # 使用传入的dataset_cls动态创建数据集实例
            dataset = dataset_cls(
                parallel_state=parallel_state,
                dataset_type='LLM',
                data_prefix=data_prefix,
                is_packed_data=True,
                tokenizer=tokenizer,
                seq_length=seq_length,
                num_samples=train_valid_test_num_samples[index],
                name=name,
                documents=documents,
                seed=seed,
                full_shuffle_instruction_dataset=full_shuffle_instruction_dataset,
                no_shuffle=no_shuffle,
                reset_position_ids=reset_position_ids,
                prompt_type=prompt_type,
                prompt_type_path=prompt_type_path,
                extra_param=extra_param
            )

        return dataset

    train_dataset = build_dataset(0, 'train')
    valid_dataset = build_dataset(1, 'valid')
    test_dataset = build_dataset(2, 'test')

    return train_dataset, valid_dataset, test_dataset


def get_train_valid_test_split_(splits_string, size):
    """ Get dataset splits from comma or '/' separated string list."""

    splits = []
    if splits_string.find(',') != -1:
        splits = [float(s) for s in splits_string.split(',')]
    elif splits_string.find('/') != -1:
        splits = [float(s) for s in splits_string.split('/')]
    else:
        splits = [float(splits_string)]
    while len(splits) < 3:
        splits.append(0.)
    splits = splits[:3]
    splits_sum = sum(splits)

    if splits_sum <= 0.0:
        raise ValueError("splits_num {} should be lager than 0".format(splits_sum))

    splits = [split / splits_sum for split in splits]
    splits_index = [0]
    for index, split in enumerate(splits):
        splits_index.append(splits_index[index] +
                            int(round(split * float(size))))
    diff = splits_index[-1] - size
    for index in range(1, len(splits_index)):
        splits_index[index] -= diff

    if len(splits_index) != 4:
        raise ValueError("the length of splits_index {} should be 4".format(len(splits_index)))
    if splits_index[-1] != size:
        raise ValueError("splits_index[-1] {} and size {} are supposed to be equal".format(splits_index[-1], size))
    return splits_index


def _get_weight_from_str(weight: str):
    try:
        return float(weight)
    except ValueError:
        return None


def _get_weight_from_blend(blend: List[str]) -> Optional[Tuple[List[str]]]:
    extracted_weights = [_get_weight_from_str(weight) for weight in blend[::2]]
    weight_is_none = [weight is None for weight in extracted_weights]
    if all(weight_is_none):
        return None
    if any(weight_is_none) or len(extracted_weights) * 2 != len(blend):
        raise ValueError(f'Incomplete weights in blend {blend}.')
    return extracted_weights


def _get_blend_from_list(
        blend: List[str],
) -> Optional[Tuple[List[str], Optional[List[float]]]]:
    weight_per_dataset = _get_weight_from_blend(blend)

    if weight_per_dataset is None:
        raw_prefix_per_dataset = blend
    else:
        raw_prefix_per_dataset = blend[1::2]

    prefix_per_dataset = [rppd.strip() for rppd in raw_prefix_per_dataset]

    return prefix_per_dataset, weight_per_dataset


def _build_categories_from_dicts(data_path):
    blend = []
    categories = []
    if (isinstance(data_path, omegaconf.listconfig.ListConfig) and
            all([isinstance(sub_dataset, omegaconf.dictconfig.DictConfig) for sub_dataset in data_path])):
        for sub_dataset in data_path:
            blend.extend([sub_dataset['weight'], sub_dataset['path']])
        categories = [sub_dataset['category'] for sub_dataset in data_path if 'category' in sub_dataset]
    if len(categories) * 2 != len(blend):
        categories = None
    return blend, categories


def build_blended_dataset(
        data_prefix,
        splits_string,
        seq_length: int,
        train_valid_test_num_samples,
        **kwargs
):
    """Build train, valid, and test datasets."""
    categories = None
    if isinstance(data_prefix, str):
        data_prefix = data_prefix.split(',')
    elif isinstance(data_prefix, List) and len(data_prefix) == 1:
        data_prefix = data_prefix[0].split(',')
    else:
        data_prefix, categories = _build_categories_from_dicts(data_prefix)
    blend = _get_blend_from_list(data_prefix)
    paths, weights = blend
    if categories and len(paths) != len(categories):
        raise ValueError(
            f"Number of datasets {len(paths)} is not equal to number of dataset categories {len(categories)}")

    all_train_datasets, all_valid_datasets, all_test_datasets = [], [], []

    # For now, we build every blended dataset with max size, since we cannot determine num_samples until it has been
    # built.
    for path in paths:
        train_dataset, valid_dataset, test_dataset = _build_train_valid_test_datasets(
            path,
            splits_string,
            seq_length=seq_length,
            train_valid_test_num_samples=train_valid_test_num_samples,
            **kwargs
        )
        all_train_datasets.append(train_dataset)
        all_valid_datasets.append(valid_dataset)
        all_test_datasets.append(test_dataset)

    blended_train_datasets = BlendedDataset(weights, all_train_datasets, categories, train_valid_test_num_samples[0],
                                            seq_length, **kwargs) if any(all_train_datasets) else None
    blended_valid_datasets = BlendedDataset(weights, all_valid_datasets, categories, train_valid_test_num_samples[1],
                                            seq_length, **kwargs) if any(all_valid_datasets) else None
    blended_test_datasets = BlendedDataset(weights, all_test_datasets, categories, train_valid_test_num_samples[2],
                                           seq_length, **kwargs) if any(all_test_datasets) else None

    return blended_train_datasets, blended_valid_datasets, blended_test_datasets