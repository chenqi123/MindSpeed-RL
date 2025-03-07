# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
from typing import List

import ray
from vllm import LLM, SamplingParams


class InferActor():
    def __init__(self,
                 model_path: str,
                 infer_tensor_parallel_size: int = 1,
                 seed: int = 1234,
                 max_num_seqs: int = 64,
                 max_new_tokens: int = 2048,
                 top_p: float = 0.8,
                 top_k: int = 10,
                 temperature: float = 1.0,
                 repetition_penalty: float = 1.0,
                 ):
        self.llm = None
        self.sampling_params = None
        self.model_path = model_path
        self.infer_tensor_parallel_size = infer_tensor_parallel_size
        self.seed = seed
        self.max_num_seqs = max_num_seqs
        self.max_new_tokens = max_new_tokens
        self.top_p = top_p
        self.top_k = top_k
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty

    def init_vLLM(self):
        """
        初始化离线推理接口 vLLM.LLM()
        """
        self.llm = LLM(
            model=self.model_path,
            tensor_parallel_size=self.infer_tensor_parallel_size,
            trust_remote_code=True,
            seed=self.seed,
            max_num_seqs=self.max_num_seqs
        )

        # Create a sampling params object.
        self.sampling_params = SamplingParams(
            max_tokens=self.max_new_tokens,
            top_p=self.top_p,
            top_k=self.top_k,
            temperature=self.temperature,
            repetition_penalty=self.repetition_penalty
        )

    def generate_sequences(self, prompts: List[str]):
        """generate sequences via vLLM offline inference"""
        outputs = self.llm.generate(prompts, self.sampling_params)

        return outputs


@ray.remote
class RayInferActor(InferActor):
    def __init__(self,
                 model_path: str,
                 infer_tensor_parallel_size: int = 1,
                 seed: int = 1234,
                 max_num_seqs: int = 64,
                 max_new_tokens: int = 2048,
                 top_p: float = 0.8,
                 top_k: int = 10,
                 temperature: float = 1.0,
                 repetition_penalty: float = 1.0,):
        super().__init__(model_path,
                         infer_tensor_parallel_size,
                         seed,
                         max_num_seqs,
                         max_new_tokens,
                         top_p,
                         top_k,
                         temperature,
                         repetition_penalty)
