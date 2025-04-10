# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
# Copyright (c) 2025, OpenRLHF. All Rights Reserved.

import os
from typing import Dict, Any, Callable

from datasets import interleave_datasets, load_dataset, load_from_disk
from datasets.combine import DatasetType
from torch.utils.data import Dataset
from tqdm import tqdm


def preprocess_data(data: Dict[str, Any], input_template: str = None, input_key: str = "input",
                    apply_chat_template: Callable = None) -> str:
    if apply_chat_template:
        chat = data[input_key]
        if isinstance(chat, str):
            chat = [{"role": "user", "content": chat}]
        prompt = apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    else:
        prompt = data[input_key] if input_key in data.keys() else None
        if input_template:
            prompt = input_template.format(prompt)
    return prompt


def load_single_dataset(dataset: str, data_dir: str = None):
    """
    Load a single dataset given its path or identifier.
    Supports loading from different sources: local files, remote datasets, or directories.
    """
    dataset = dataset.strip()
    ext = os.path.splitext(dataset)[-1]

    # local python script
    if ext == ".py" or (
            os.path.isdir(dataset) and os.path.exists(os.path.join(dataset, f"{os.path.basename(dataset)}.py"))):
        data = load_dataset(dataset, trust_remote_code=True)
    # local text file
    elif ext in [".json", ".jsonl", ".csv", ".parquet"]:
        ext = ext.lower().strip(".")
        if ext == "jsonl":
            ext = "json"
        data = load_dataset(ext, data_files=dataset)
    # remote/local folder or common file
    else:
        data = load_dataset(dataset, data_dir=data_dir)
    return data


def load_datasets(
        datasets_path: str,
        probabilities: str = None,
        seed: int = 42,
        max_count: int = -1,
        train_split: str = "train"
) -> DatasetType:
    datasets_path = datasets_path.split(",")
    if probabilities is None:
        probabilities = [1.0] * len(datasets_path)
    else:
        probabilities = list(map(float, probabilities.split(",")))
        assert len(probabilities) == len(datasets_path)

    train_data_list = []

    for _, dataset in enumerate(datasets_path):
        print(f"dataset: {dataset}")

        data_dir = dataset.split("@")[1].strip() if "@" in dataset else ""
        dataset_name = dataset.split("@")[0].strip()

        # Call load_single_dataset to load the dataset
        data = load_single_dataset(dataset_name, data_dir)

        # Select train data
        if train_split and train_split in data:
            max_count = min(max_count, len(data[train_split])) if max_count > 0 else len(data[train_split])
            train_data = data[train_split].select(range(max_count))
        else:
            max_count = min(max_count, len(data)) if max_count > 0 else len(data)
            train_data = data.select(range(max_count))
        train_data_list.append(train_data)

    # Merge datasets
    train_dataset = interleave_datasets(
        train_data_list,
        probabilities=probabilities,
        seed=seed,
    )

    return train_dataset


class PromptGtAnswerDataset(Dataset):
    '''
    Base configuration class.
    '''
    def __init__(
            self,
            dataset: DatasetType,
            tokenizer: Callable,
            map_keys: Dict[str, str],
            apply_chat_template: bool = False,
            input_template: str = None,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer

        self.input_template = input_template
        input_key = map_keys.get("prompt", None)
        gt_answer_key = map_keys.get("gt_answer", None)

        if apply_chat_template:
            apply_chat_template = self.tokenizer.apply_chat_template

        self.prompts = []
        self.gt_answers = []
        for data in tqdm(dataset, desc="Preprocessing data"):
            prompt = preprocess_data(data, input_template, input_key, apply_chat_template)
            gt_answer = preprocess_data(data, input_key=gt_answer_key)
            self.prompts.append(prompt)
            self.gt_answers.append(gt_answer)

    def __len__(self):
        length = len(self.prompts)
        return length

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "gt_answer": self.gt_answers[idx]}
