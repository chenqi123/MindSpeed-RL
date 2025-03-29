import os
from typing import Dict, Optional, Any


import torch
from datasets import interleave_datasets, load_dataset, load_from_disk
from transformers import PreTrainedTokenizer, ProcessorMixin
import torchvision.transforms as transforms


from mindspeed_rl.datasets.utils import get_tokenizer, get_processor, process_image, get_rope_index, postprocess_data
from mindspeed_rl.datasets.base_dataset import BaseDataset
from mindspeed_rl.datasets.formatter import SYSTEM_PROMPT


class MMDataset(BaseDataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        prompt_key: str = "prompt",
        answer_key: str = "answer",
        image_key: str = "images",
        max_prompt_length: int = 1024,
        truncation: str = "error",
        system_prompt: str = None,
        max_pixels: int = None,
        min_pixels: int = None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.prompt_key = prompt_key
        self.answer_key = answer_key
        self.image_key = image_key
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.system_prompt = system_prompt
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels

        if "@" in data_path:
            data_path, data_split = data_path.split("@")
        else:
            data_split = "train"

        if os.path.isdir(data_path):
            dataset = load_dataset("parquet", data_dir=data_path, split="train")
        elif os.path.isfile(data_path):
            dataset = load_dataset("parquet", data_files=data_path, split="train")
        else:  # remote dataset
            dataset = load_dataset(data_path, split=data_split)

        super().__init__(dataset)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row_dict: dict = self.dataset[index]
        messages = [{"role": "user", "content": row_dict[self.prompt_key]}]
        if self.system_prompt:
            messages.insert(0, {"role": "system", "content": self.system_prompt})

        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        to_tensor = transforms.ToTensor()

        if self.image_key in row_dict:
            prompt = prompt.replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>")
            row_dict["multi_modal_data"] = {
                "image": [
                    process_image(image, self.max_pixels, self.min_pixels) for image in row_dict.pop(self.image_key)
                ]
            }
            row_dict["image"] = to_tensor(row_dict["multi_modal_data"]["image"][0])
            row_dict["image_shape"] = torch.tensor(row_dict["image"].shape).unsqueeze(0)
            row_dict["image"] = row_dict["image"].reshape(1, -1)
            model_inputs = self.processor(row_dict["multi_modal_data"]["image"], prompt, return_tensors="pt")
            input_ids = model_inputs.pop("input_ids")[0]
            attention_mask = model_inputs.pop("attention_mask")[0]
            row_dict["multi_modal_inputs"] = dict(model_inputs)
            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids,
                image_grid_thw=model_inputs["image_grid_thw"],
                attention_mask=attention_mask,
            )  # (3, seq_length)
        else:
            model_inputs = self.tokenizer([prompt], add_special_tokens=False, return_tensors="pt")
            input_ids = model_inputs.pop("input_ids")[0]
            attention_mask = model_inputs.pop("attention_mask")[0]
            position_ids = torch.clip(attention_mask.cumsum(dim=0) - 1, min=0, max=None)  # (seq_length,)

        input_ids, attention_mask, position_ids = postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )
        row_dict["input_ids"] = input_ids
        row_dict["attention_mask"] = attention_mask
        row_dict["position_ids"] = position_ids
        row_dict["prompts"] = self.tokenizer.encode(prompt, add_special_tokens=False)
        row_dict["labels"] = row_dict.pop(self.answer_key)
        row_dict["pixel_values"] = row_dict["multi_modal_inputs"]["pixel_values"]
        row_dict["image_grid_thw"] = row_dict["multi_modal_inputs"]["image_grid_thw"]
        del row_dict["multi_modal_inputs"]
        del row_dict["multi_modal_data"]
        return row_dict

# =================以下为测试部分=================
# data_path = "/home/c30061641/data/dataset/geometry3k"
# tokenizer = get_tokenizer("/home/c30061641/data/model/Qwen2.5-7B-Instruct", trust_remote_code=False, use_fast=True)
# processor = get_processor("/home/c30061641/data/model/Qwen2.5-7B-Instruct", trust_remote_code=False, use_fast=True)
# prompt_key = "problem"
# answer_key = "answer"
# image_key = "images"
# max_prompt_length = 2048
# max_pixels = 4194304
# min_pixels = 262144

# other_params = {
#     "data_path": data_path,
#     "tokenizer": tokenizer,
#     "processor": processor,
#     "prompt_key": prompt_key,
#     "answer_key": answer_key,
#     "image_key": image_key,
#     "max_prompt_length": max_prompt_length,
#     "truncation": "right",
#     "system_prompt": SYSTEM_PROMPT,
#     "min_pixels": min_pixels,
#     "max_pixels": max_pixels,
# }

# dataset = MMDataset(**other_params)
# breakpoint()
# print("======dataset=======")
# print(dataset.dataset)


# from mindspeed_rl.datasets.data_samplers import PromptSampler
# class PromptDataLoader(torch.utils.data.DataLoader):
#     def __init__(self, dataset, consumed_samples):
#         batch_sampler = PromptSampler(
#             total_samples=len(dataset),
#             consumed_samples=consumed_samples,
#             batch_size= 4)

#         def collator(features, return_tensors=None):
#             features_dict = {}

#             features_dict["prompts"] = [torch.tensor(value['input_ids']) for value in features]

#             for add_key in ['labels',]:
#                 features_dict[add_key] = [torch.tensor(value[add_key]) for value in features]

#             return features_dict

#         super().__init__(dataset,
#                         batch_sampler=batch_sampler,
#                         num_workers=0,
#                         generator=torch.Generator().manual_seed(1234),
#                         collate_fn=collator,
#                         pin_memory=True
#                          )

# data_loader = PromptDataLoader(dataset, None)

# print("======FINISH=======")