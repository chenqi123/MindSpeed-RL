# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
 
from typing import List
 
import ray
from vllm import LLM, SamplingParams
 
from mindspeed_rl.config_cls.base_config import BaseConfig
 
 
class InferActor():
    def __init__(self, config: BaseConfig):
        self.llm = None
        self.sampling_params = None
        self.config = config
 
    def init_vLLM(self):
        """
        初始化离线推理接口 vLLM.LLM()
        """
        self.llm = LLM(
            model=self.config.model_path,
            tensor_parallel_size=self.config.infer_tensor_parallel_size,
            trust_remote_code=True,
            seed=self.config.seed,
            max_num_seqs=self.config.max_num_seqs
        )
 
        # Create a sampling params object.
        self.sampling_params = SamplingParams(
            max_tokens=self.config.max_new_tokens,
            top_p=self.config.top_p,
            temperature=self.config.temperature,
            repetition_penalty=self.config.repetition_penalty,
        )
 
    def generate_sequences(self, prompts: List[str]):
        """generate sequences via vLLM offline inference"""
        outputs = self.llm.generate(prompts, self.sampling_params)
 
        return outputs
 
 
@ray.remote
class RayInferActor(InferActor):
    def __init__(self, config):
        super().__init__(config)