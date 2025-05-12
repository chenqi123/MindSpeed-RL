from mindspeed_rl.config_cls.base_config import BaseConfig


class MultiModalDataConfig(BaseConfig):
    def __init__(self, config_dict):
        # Multimodal dataset prompt key
        self.prompt_key: str = None

        # Multimodal dataset answer key
        self.answer_key: str = None

        # Multimodal dataset image key
        self.image_key: str = None

        # Multimodal dataset tokenizer truncation
        self.truncation: str = None

        # Shuffle dataset
        self.shuffle: bool = True

        # Multimodal dataset maximum pixels
        self.max_pixels: int = None

        # Multimodal dataset minimum pixels
        self.min_pixels: int = None

        if config_dict is not None:
            self.update(config_dict)