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
"""
The vllm_rollout that can be applied in different backend
When working with FSDP:
- Use DTensor weight loader (recommended) or HF weight loader
- Utilize state_dict from the FSDP to synchronize the weights among tp ranks in vLLM
When working with Megatron:
- Use Megatron weight loader
- During training, only the current pp stage holds the parameters
- Before inference, broadcast the parameters of the current pp rank to all other pp ranks (all pp ranks holds all the parameters)
- Bind the parameters to the inference engine
- Do inference in tp. pp is treated as additional dp
- After inference, all the parameters that doesn't belong to this pp rank is freed.
"""
import os
from contextlib import contextmanager
import torch
import torch.distributed
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from vllm import LLM

from mindspeed_rl.models.base.inference_engine_base import BaseInferEngine
from mindspeed_rl.models.rollout.vllm_adapter.parallel_state import initialize_parallel_state
from vllm import SamplingParams
from mindspeed_rl.models.rollout.vllm_adapter.megatron_weight_loaders import load_megatron_weights, update_megatron_weight_loader
from mindspeed_rl.models.rollout.vllm_adapter.vllm_model_loader import DummyMegatronModelLoader
import os
import ray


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
    """
    def __init__(
        self,
        num_attention_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        num_experts: int,
        moe_intermediate_size: int
    ):
        self.num_attention_heads = num_attention_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.num_experts = num_experts
        self.moe_intermediate_size = moe_intermediate_size


class SamplingConfig:
    def __init__(
            self,
            num_completions: int = 1,
            logprobs: int = 1,
            max_tokens: int = 128,
            best_of: int = 2,
            top_p: float = 1.0,
            top_k: int = 50,
            min_p: float = 0.0,
            temperature: float = 0.2,
            detokenize: bool = False
    ):
        """
        Initialize the sampling configuration for text generation.

        Args:
            num_completions (int): The number of independent completions to generate for each input prompt.
                                   For example, if set to 3, the model will generate 3 different responses.
            logprobs (int): The number of top tokens to return log probabilities for. If set to 1, the model
                            will return the log probability of the most likely token at each step.
            max_tokens (int): The maximum number of tokens to generate in the output. The model will stop
                              generating once this limit is reached.
            best_of (int): The number of candidate completions to generate internally before returning the best one.
                           For example, if set to 5, the model will generate 5 candidates and return the one with
                           the highest probability.
            top_p (float): The cumulative probability threshold for nucleus sampling. The model will only consider
                           the smallest set of tokens whose cumulative probability exceeds this value.
                           For example, if set to 0.9, the model will sample from the top tokens that make up 90%
                           of the probability mass.
            top_k (int): The number of highest-probability tokens to consider for sampling. The model will only
                         sample from the top `k` tokens at each step.
            min_p (float): The minimum probability threshold for token selection. Tokens with probabilities below
                           this threshold will be excluded from consideration.
            temperature (float): Controls the randomness of predictions by scaling the logits before applying softmax.
                                 Lower values (e.g., 0.2) make the output more deterministic, while higher values
                                 (e.g., 1.0) make it more random.
            detokenize (bool): Whether to convert the generated tokens back into a human-readable string. If False,
                               the output will remain in tokenized form.
        """
        self.num_completions = num_completions
        self.logprobs = logprobs
        self.max_tokens = max_tokens
        self.best_of = best_of
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.temperature = temperature
        self.detokenize = detokenize
class VLLMInferEngine(BaseInferEngine):
    def __init__(
            self,
            tokenizer_name_or_path: str,
            train_tensor_parallel_size: int,
            train_pipeline_parallel_size: int,
            train_expert_parallel_size: int,
            infer_tensor_parallel_size: int,
            infer_pipeline_parallel_size: int,
            infer_expert_parallel_size: int,
            megatron_model_parameters: MegatronModelParameters,
            sampling_config: SamplingConfig,  # Specific to VLLMInferEngine
            max_num_seqs: int = 1,
            max_model_len: int = 2048,
            dtype: str = "bfloat16",
            gpu_memory_utilization: float = 0.5,
            trust_remote_code: bool = True,
            **kwargs
    ):
        """
        Initialize the VLLM inference engine.

        Args:
            tokenizer_name_or_path (str): Path or name of the tokenizer.
            train_tensor_parallel_size (int): Tensor parallel size during training.
            train_pipeline_parallel_size (int): Pipeline parallel size during training.
            train_expert_parallel_size (int): Expert parallel size during training.
            infer_tensor_parallel_size (int): Tensor parallel size during inference.
            infer_pipeline_parallel_size (int): Pipeline parallel size during inference.
            infer_expert_parallel_size (int): Expert parallel size during inference.
            sampling_config (SamplingConfig): Configuration for text generation sampling.
            max_num_seqs (int): Maximum number of sequences to process simultaneously. Default is 1.
            max_model_len (int): Maximum model length (in tokens). Default is 2048.
            dtype (str): Data type for model weights. Default is "bfloat16".
            gpu_memory_utilization (float): GPU memory utilization factor. Default is 0.5.
            trust_remote_code (bool): Whether to trust remote code (e.g., for custom tokenizers).
            **kwargs: Additional keyword arguments.
        """
        # Call the parent class's __init__ method
        super().__init__(
            tokenizer_name_or_path=tokenizer_name_or_path,
            train_tensor_parallel_size=train_tensor_parallel_size,
            train_pipeline_parallel_size=train_pipeline_parallel_size,
            train_expert_parallel_size=train_expert_parallel_size,
            infer_tensor_parallel_size=infer_tensor_parallel_size,
            infer_pipeline_parallel_size=infer_pipeline_parallel_size,
            infer_expert_parallel_size=infer_expert_parallel_size,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=trust_remote_code,
            **kwargs
        )
        # Additional initialization logic for VLLMInferEngine
        print("Entering VLLMInferEngine::__init__")
        
        # Initialize sampling parameters from SamplingConfig
        self.sampling_config = sampling_config
        self.sampling_params = SamplingParams(
            n=sampling_config.num_completions,
            logprobs=sampling_config.logprobs,
            max_tokens=sampling_config.max_tokens,
            best_of=sampling_config.best_of,
            top_p=sampling_config.top_p,
            top_k=sampling_config.top_k,
            min_p=sampling_config.min_p,
            temperature=sampling_config.temperature,
            detokenize=sampling_config.detokenize
        )

        self.megatron_model_parameters = megatron_model_parameters

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path,
            trust_remote_code=trust_remote_code
        )

        # Set up local rank using the helper function
        self.local_rank = get_local_rank()
        os.environ["LOCAL_RANK"] = str(self.local_rank)

        # Initialize parallel state if tensor parallel size is specified
        if train_tensor_parallel_size is not None:
            num_tp_per_train_tp = train_tensor_parallel_size // infer_tensor_parallel_size
            os.environ['CUDA_TIMER_STREAM_KAFKA_ENABLE'] = '0'
            os.environ['MEGATRON_IMPORT_TIMERS'] = '0'
            initialize_parallel_state(
                tensor_model_parallel_size=infer_tensor_parallel_size,
                num_tp_per_train_tp=num_tp_per_train_tp,
                pipeline_model_parallel_size=infer_pipeline_parallel_size
            )

        update_megatron_weight_loader()



        # Initialize the LLM engine
        self.llm = LLM(
            model=tokenizer_name_or_path,
            trust_remote_code=trust_remote_code,
            tensor_parallel_size=infer_tensor_parallel_size,
            load_format=DummyMegatronModelLoader,
            distributed_executor_backend="external_launcher",
            dtype=dtype,
            enforce_eager=False,
            skip_tokenizer_init=False,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len
        )

        self.pad_token_id = self.tokenizer.pad_token_id
        self.cpu_model = None
        self.free_cache_engine()

    def init_cache_engine(self):
        self.llm.llm_engine.model_executor.driver_worker.worker._init_cache_engine()

    def free_cache_engine(self):
        ctx = self.llm.llm_engine.model_executor.driver_worker.worker.compilation_config.static_forward_context
        from vllm.attention import AttentionType
        layer_need_kv_cache = [
            layer_name for layer_name in ctx
            if ctx[layer_name].attn_type in (AttentionType.DECODER,
                                             AttentionType.ENCODER_DECODER)
        ]
        for layer_name in layer_need_kv_cache:
            ctx[layer_name].kv_cache = [
                torch.tensor([]) for _ in range(
                    self.llm.llm_engine.vllm_config.parallel_config.pipeline_parallel_size)
            ]

        self.llm.llm_engine.model_executor.driver_worker.worker.cache_engine = None
        self.llm.llm_engine.model_executor.driver_worker.worker.gpu_cache = None

    def offload_model_weights(self):
        if self.cpu_model == None:
            self.cpu_model = {}
            for name, params in self.llm.llm_engine.model_executor.driver_worker.worker.model_runner.model.named_parameters():
                self.cpu_model[name] = torch.empty_like(params, device="cpu")
                params.data = self.cpu_model[name]
        else:
            for name, params in self.llm.llm_engine.model_executor.driver_worker.worker.model_runner.model.named_parameters():
                params.data = self.cpu_model[name]

    def sync_model_weights(self, params, load_format='megatron'):
        load_megatron_weights(params, 
            self.llm.llm_engine.model_executor.driver_worker.worker.model_runner.model, 
            self.megatron_model_parameters)

    def generate(self,
                 prompts=None,
                 sampling_params=None,
                 prompt_token_ids=None,
                 use_tqdm=None,
                 **kwargs):
        response = self.llm.generate(
            prompts=None,
            sampling_params=self.sampling_params,
            prompt_token_ids=prompt_token_ids,
        )
        # print(response[0])
        return self._post_process_outputs(response)

    @torch.no_grad()
    def generate_sequences(self, idx_list, **kwargs):
        self.init_cache_engine()
        with self.update_sampling_params(**kwargs):
            outs = self.generate(
                prompts=None,
                sampling_params=self.sampling_params,
                prompt_token_ids=idx_list,
                use_tqdm=False
            )
        self.free_cache_engine()
        return outs

    def _post_process_outputs(self, request_outputs):
        output_token_ids = []
        logprobs = []
        for request_output in request_outputs:  # List[RequestOutput]
            outputs = request_output.outputs
            for output in outputs:  # List[CompletionOutput], usually len == 1
                output_token_ids.append(torch.tensor(output.token_ids))
                logprobs_dicts = output.logprobs
                if logprobs_dicts is not None:
                    logprob = []
                    for logprobs_dict, id in zip(logprobs_dicts,
                                                 output.token_ids):
                        logprob.append(logprobs_dict[id].logprob)
                    logprobs.append(torch.tensor(logprob))

        pad_token_id = (
            self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id)
        output_token_ids = pad_sequence(output_token_ids, batch_first=True,
                                        padding_value=pad_token_id)
        if len(logprobs) > 0:
            logprobs = pad_sequence(logprobs, batch_first=True,
                                    padding_value=pad_token_id)
        return output_token_ids, logprobs

    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    old_sampling_params_args[key] = old_value
                    setattr(self.sampling_params, key, value)
        yield
        # roll back to previous sampling params
        # if len(old_sampling_params_args):
        for key, value in old_sampling_params_args.items():
            setattr(self.sampling_params, key, value)

    def chat(self, conversation, sampling_params=None):
        outputs = self.llm.chat(
            conversation,
            sampling_params=sampling_params if sampling_params else self.sampling_params,
            use_tqdm=False)
        return outputs



def get_local_rank() -> int:
    """
    Determine the local rank based on the runtime context.
    - If launched via `torchrun`, the `LOCAL_RANK` environment variable is used.
    - If launched via `ray`, the rank is obtained from the ray runtime context.
    - If neither is available, defaults to 0 (for testing or single-process scenarios).

    Returns:
        int: The local rank of the current process.
    """
    # Check if launched via torchrun (LOCAL_RANK is set)
    if "LOCAL_RANK" in os.environ:
        return int(os.environ["LOCAL_RANK"])
    
    # Check if launched via ray
    try:
        # Get the local rank from ray's runtime context
        local_rank_str = ray.get_runtime_context().get_accelerator_ids()["NPU"][0]
        os.environ["LOCAL_RANK"] = local_rank_str
        return int(local_rank_str)

    except Exception as e:
        print(f"Warning: Failed to get local rank from ray runtime context. Error: {e}")
    
    # Default to 0 (for testing or single-process scenarios)
    print("Warning: Unable to determine local rank. Defaulting to 0.")
    return 0