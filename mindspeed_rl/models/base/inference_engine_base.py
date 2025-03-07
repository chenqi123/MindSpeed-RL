# Copyright 2024 Bytedance Ltd. and/or its affiliates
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


from abc import ABC, abstractmethod


from abc import ABC



class MegatronModelParameters:
    """
    Configuration parameters for the Megatron model.

    Attributes:
        num_attention_heads: Number of attention heads in the model.
        q_lora_rank: Rank for the LoRA adaptation of the query matrices.
        kv_lora_rank: Rank for the LoRA adaptation of the key and value matrices.
        qk_rope_head_dim: Dimension of the Rotary Position Embeddings (RoPE) for query and key.
        num_experts: Number of experts in the Mixture of Experts (MoE) layer.
        moe_intermediate_size: Intermediate size in the Mixture of Experts (MoE) layer.
        tensor_model_parallel_size: Size of the tensor model parallelism.
        num_query_groups: Number of query groups.
        group_query_attention: Whether to use group query attention.
    """
    def __init__(
        self,
        num_attention_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        num_experts: int,
        moe_intermediate_size: int,
        tensor_model_parallel_size: int,
        num_query_groups: int,
        group_query_attention: bool
    ):
        self.num_attention_heads = num_attention_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.num_experts = num_experts
        self.moe_intermediate_size = moe_intermediate_size
        self.tensor_model_parallel_size = tensor_model_parallel_size
        self.num_query_groups = num_query_groups
        self.group_query_attention = group_query_attention


class BaseInferEngine(ABC):
    """
    This is the base class for the inference engine.
    It initializes the necessary parameters for the inference process,
    including tokenizer information, parallel sizes during training and inference,
    model length limits, data types, GPU memory utilization, and trust settings for remote code.
    """
    def __init__(
            self,
            tokenizer_name_or_path: str,
            train_tensor_parallel_size: int,
            train_pipeline_parallel_size: int,
            train_expert_parallel_size: int = 1,
            infer_tensor_parallel_size: int = 8,
            infer_pipeline_parallel_size: int = 1,
            infer_expert_parallel_size: int = 1,
            max_num_seqs: int = 1,  # Default value set to 1
            max_model_len: int = 2048,  # Default value set to 2048
            dtype: str = "bfloat16",  # Default value set to "bfloat16"
            gpu_memory_utilization: float = 0.5,  # Default value set to 0.5
            trust_remote_code: bool = True
    ):
        """
        Initialize the base inference engine.

        Args:
            tokenizer_name_or_path (str): Path or name of the tokenizer.
            train_tensor_parallel_size (int): Tensor parallel size during training.
            train_pipeline_parallel_size (int): Pipeline parallel size during training.
            train_expert_parallel_size (int): Expert parallel size during training.
            infer_tensor_parallel_size (int): Tensor parallel size during inference.
            infer_pipeline_parallel_size (int): Pipeline parallel size during inference.
            infer_expert_parallel_size (int): Expert parallel size during inference.
            max_num_seqs (int): Maximum number of sequences to process simultaneously. Default is 1.
            max_model_len (int): Maximum model length (in tokens). Default is 2048.
            dtype (str): Data type for model weights. Default is "bfloat16".
            gpu_memory_utilization (float): GPU memory utilization factor. Default is 0.5.
            trust_remote_code (bool): Whether to trust remote code (e.g., for custom tokenizers).
        """
        self.tokenizer_name_or_path = tokenizer_name_or_path
        self.train_tensor_parallel_size = train_tensor_parallel_size
        self.train_pipeline_parallel_size = train_pipeline_parallel_size
        self.train_expert_parallel_size = train_expert_parallel_size
        self.infer_tensor_parallel_size = infer_tensor_parallel_size
        self.infer_pipeline_parallel_size = infer_pipeline_parallel_size
        self.infer_expert_parallel_size = infer_expert_parallel_size
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len
        self.dtype = dtype
        self.gpu_memory_utilization = gpu_memory_utilization
        self.trust_remote_code = trust_remote_code



    @abstractmethod
    def init_cache_engine(self):
        pass

    @abstractmethod
    def free_cache_engine(self):
        pass

    @abstractmethod
    def offload_model_weights(self):
        pass

    @abstractmethod
    def sync_model_weights(self, params, load_format='megatron'):
        pass

    @abstractmethod
    def generate_sequences(self,
                           prompts=None,
                           sampling_params=None,
                           prompt_token_ids=None,
                           use_tqdm=None,
                           **kwargs):
        pass
