from mindspeed_rl.datasets.multimodal_dataset import MultiModalDataset
from mindspeed_rl.datasets.dataloader import MultiModalDataLoader
from mindspeed_rl.utils.tokenizer import get_tokenizer
from mindspeed_rl.datasets.mm_utils import get_processor

from tests.test_tools.dist_test import DistributedTest
from mindspeed_rl.config_cls.megatron_config import MegatronConfig


class TestMultimodalDataset(DistributedTest):
    world_size = 1

    def test_prompt_dataset(self):
        hf_directory = '/data/models/Qwen2_5-VL-3B-Instruct'
        data_path = '/data/datasets/multimodal/multi_pic_dataset_100.parquet'
        hf_tokenizer = get_tokenizer(hf_directory)
        processor = get_processor(model_path=hf_directory, usr_fast=True)
        dataset = MultiModalDataset(
            data_path=data_path,
            tokenizer=hf_tokenizer,
            processor=processor,
            prompt_key='prompt',
            image_key='images',
            video_key='videos',
            max_prompt_length=1024,
            return_raw_chat=False,
            truncation='left'
        )
        dummy_config = MegatronConfig({}, {})
        dummy_config.global_batch_size = 1
        dummy_config.no_shuffle = True
        dummy_config.num_workers = 0
        dataloader = MultiModalDataLoader(dataset, dummy_config.global_batch_size,
                                          dummy_config.num_workers, dummy_config.seed,
                                          dummy_config.dataset_additional_keys,
                                          dummy_config.no_shuffle)
        for item in dataloader:
            assert item['prompts'][0][0] == 151644
            break

