# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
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
Megatron Sharding Mananger:
Manager used to shard weight and offload/onload optimizer from training stage to inference stage
"""
from itertools import chain
from collections import defaultdict

import os
import torch
import torch.distributed
import vllm.distributed.parallel_state as ps
from mindspeed_rl.utils.loggers import Loggers

from mindspeed_rl.workers.resharding.vllm_weight_container import MegatronStyleVllmWeightContainer
from mindspeed_rl.workers.resharding.weight_adaptor import get_weight_adaptor

logger = Loggers(
    name="vllm_engine_inference",
)
class MegatronOffLoader:
    def __init__(self, megatron_model=None, optimizer=None, wrap_with_ddp=True):
        self.optimizer = optimizer
        self.model = megatron_model
        self.wrap_with_ddp = wrap_with_ddp

        self.tensor_to_cpu_states_map = dict()

    def offload_grad(self):
        for model in self.model:
            for buffer in chain(model.buffers, model.expert_parallel_buffers):
                self.swap_tensors_to_host(buffer.grad_data)

    def onload_grad(self):
        for model in self.model:
            for buffer in chain(model.buffers, model.expert_parallel_buffers):
                self.swap_tensors_to_device(buffer.grad_data)

    def offload_optimizer(self):
        if hasattr(self.optimizer, "chained_optimizers"):
            optimizers = self.optimizer.chained_optimizers
        else:
            optimizers = [self.optimizer]
        for optimizer in optimizers:
            for param_group in optimizer.optimizer.param_groups:
                for param in param_group['params']:
                    param.data = param.data.to("cpu", non_blocking=False)
            optimizer.optimizer.state = self._move_to_device(optimizer.optimizer.state,
                                                                  "cpu")


    def onload_optimizer(self):
        if hasattr(self.optimizer, "chained_optimizers"):
            optimizers = self.optimizer.chained_optimizers
        else:
            optimizers = [self.optimizer]
        for optimizer in optimizers:
            for param_group in optimizer.optimizer.param_groups:
                for param in param_group['params']:
                    param.data = param.data.to(torch.cuda.current_device(), non_blocking=False)
            optimizer.optimizer.state = self._move_to_device(optimizer.optimizer.state,
                                                                  torch.cuda.current_device())


    def _move_to_device(self, data, device):
        if isinstance(data, defaultdict):
            return defaultdict(data.default_factory,
                               {key: self._move_to_device(value, device) for key, value in data.items()})
        elif isinstance(data, dict):
            return {key: self._move_to_device(value, device) for key, value in data.items()}
        elif isinstance(data, torch.Tensor):
            return data.to(device, non_blocking=False)
        else:
            return data

    def offload_param(self):
        if self.wrap_with_ddp:
            for model in self.model:
                for buffer in chain(model.buffers, model.expert_parallel_buffers):
                    self.swap_tensors_to_host(buffer.param_data)
        else:
            for item in self.model:
                item.to('cpu')

    def onload_param(self):
        if self.wrap_with_ddp:
            for model in self.model:
                for buffer in chain(model.buffers, model.expert_parallel_buffers):
                    self.swap_tensors_to_device(buffer.param_data)
        else:
            for item in self.model:
                item.to(torch.cuda.current_device())

    def swap_tensors_to_host(self, tensor):
        if tensor not in self.tensor_to_cpu_states_map:
            self.tensor_to_cpu_states_map[tensor] = torch.empty_like(tensor, device='cpu')
        if tensor.storage().size() != 0:
            cpu_state = self.tensor_to_cpu_states_map[tensor]
            cpu_state.copy_(tensor, non_blocking=False)
            tensor.storage().resize_(0)

    def swap_tensors_to_device(self, tensor):
        if tensor.storage().size() == 0:
            cpu_state = self.tensor_to_cpu_states_map[tensor]
            tensor.storage().resize_(cpu_state.storage().size())
            tensor.copy_(cpu_state, non_blocking=False)


class MegatronShardingManager:

    def __init__(
            self,
            inference_engine,
            optimizer,
            optimizer_offload=False,
            grad_offload=False,
            train_param_offload=False,
            enable_validate=False,
            megatron_model=None,
            model_config=None,
            infer_tensor_parallel_size=None,
            infer_pipeline_parallel_size=None,
            infer_expert_parallel_size=None,
            num_layer_list=None,
            moe_tp_extend_ep=None,
            parallel_state=None,
            megatron_offloader=None
    ):
        """Megatron Sharding Manager initialization.

        Arguments:
            inference_engine (BaseInferEngine): Inference engine instance used for model execution.
            optimizer (MegatronOptimizer): Optimizer instance used for model training.
            optimizer_offload (bool): Whether to offload optimizer operations to a separate device.
            grad_offload (bool): whether to offload gradient computation to CPU during training.
            enable_validate (bool): Whether to enable communication data validate.
            megatron_model (nn.Module or nn.ModuleList): Megatron model instance.
            model_config (MegatronConfig): Configuration for the model.
            infer_tensor_parallel_size (int): Tensor parallel size during inference.
            infer_pipeline_parallel_size (int): Pipeline parallel size during inference.
            infer_expert_parallel_size (int): Expert parallel size during inference.
            num_layer_list (str): a list of number of layers, seperated by comma; e.g., 4,4,4,4.
            moe_tp_extend_ep (bool): Controls whether expert model parameters are split across multiple GPUs.
            parallel_state (ModuleType): Megatron parallel state of the model.
        """
        self.inference_engine = inference_engine
        self.optimizer = optimizer
        self.train_model = megatron_model
        weight_adaptor = get_weight_adaptor(self.inference_engine.model.__class__.__name__)
        self.weight_adaptor = weight_adaptor(model_config)

        self.vllm_weight_container = MegatronStyleVllmWeightContainer(
            megatron_model=megatron_model,
            vllm_model=self.inference_engine.model,
            model_config=model_config,
            infer_tensor_parallel_size=infer_tensor_parallel_size,
            infer_pipeline_parallel_size=infer_pipeline_parallel_size,
            infer_expert_parallel_size=infer_expert_parallel_size,
            num_layer_list=num_layer_list,
            moe_tp_extend_ep=moe_tp_extend_ep,
            parallel_state=parallel_state,
            weight_adaptor=self.weight_adaptor,
            enable_validate=enable_validate)

        self.optimizer_offload = optimizer_offload
        self.grad_offload = grad_offload
        self.train_param_offload = train_param_offload
        self.enable_validate = enable_validate
        self.inference_engine.offload_model_weights()
        self.megatron_offloader = megatron_offloader

    def __enter__(self):
        self.reshard_to_infer_mode()

    def __exit__(self, exc_type, exc_value, traceback):
        self.reshard_to_train_mode()

    def reshard_to_train_mode(self):
        self.inference_engine.offload_model_weights()
        self.offload_infer_params()
        torch.cuda.empty_cache()
        if self.optimizer_offload:
            self.megatron_offloader.onload_optimizer()
        if self.train_param_offload:
            self.megatron_offloader.onload_train_param()
        if self.grad_offload:
            self.megatron_offloader.onload_grad()
        # add empty cache after each compute
        torch.cuda.empty_cache()

    def reshard_to_infer_mode(self):
        # 先offload优化器、梯度、原始的权重，然后再onlaod权重
        if self.optimizer_offload:
            self.megatron_offloader.offload_optimizer()
        if self.grad_offload:
            self.megatron_offloader.offload_grad()
        torch.cuda.empty_cache() # 释放未使用的显存（张量被删除或显存使用减少，显存上的缓存并不会立即释放）以及碎片化问题
        # 第一次reshard to infer的时候调用如下self.megatron_offloader.onload_train_param()，推理的权重infer_params从这里获取
        if self.train_param_offload:
            self.megatron_offloader.onload_train_param()

        self.onload_infer_params() # 将memory_buffer相关的，都onload到npu上去; 包括experts memory buffer，否则会broadcast失败
        infer_params = self.vllm_weight_container.get_infer_params() # 将训练态的权重转为推理态权重，这步返回转完的结果
        
        if self.train_param_offload:
            self.megatron_offloader.offload_train_param()

        self.inference_engine.sync_model_weights(infer_params, load_format='megatron')

        vllm_weight_dict = self.inference_engine.model.state_dict()
        torch.save(vllm_weight_dict, "1.pt")

        torch.cuda.empty_cache()

    def offload_infer_params(self):
        infer_weight_buffers = self.vllm_weight_container.weight_buffers
        for buffer in infer_weight_buffers:
            buffer.offload()

    def onload_infer_params(self):
        infer_weight_buffers = self.vllm_weight_container.weight_buffers
        for buffer in infer_weight_buffers:
            buffer.onload()

    def enter_infer_mode(self):
        """
        Before:
            Empty or with training param on NPU.

        After:
            Empty.

        Process:
            1. onload training param if needed
            2. onload inference param
            3. do resharding
            4. offload training param
        """
        if self.train_param_offload:
            self.megatron_offloader.onload_param()

        self.onload_infer_params()

        infer_params = self.vllm_weight_container.get_infer_params()

        if self.train_param_offload:
            self.megatron_offloader.offload_param()

        self.inference_engine.sync_model_weights(infer_params, load_format='megatron')
        torch.cuda.empty_cache()

    def exit_infer_mode(self):
        """
        Before:
            With inference param on NPU.

        After:
            Empty.

        Process:
            1. offload inference param
        """
        self.inference_engine.offload_model_weights()
        self.offload_infer_params()
        torch.cuda.empty_cache()

    def enter_forward_mode(self):
        """
        Before:
            Empty.

        After:
            With training param on NPU.

        Process:
            1. onload training param
        """
        if self.train_param_offload:
            self.megatron_offloader.onload_param()
        torch.cuda.empty_cache()

    def enter_train_mode(self):
        """
        Before:
            With training param on NPU.

        After:
            With training param, optimizer and grad on NPU.

        Process:
            1. onload training optimizer
            2. onload training grad
        """
        if self.optimizer_offload:
            self.megatron_offloader.onload_optimizer()
        if self.grad_offload:
            self.megatron_offloader.onload_grad()
        torch.cuda.empty_cache()

    def exit_train_mode(self):
        """
        Before:
            With training param, optimizer and grad on NPU.

        After:
            With training param on NPU.

        Process:
            1. offload training optimizer
            2. offload training grad
        """
        if self.optimizer_offload:
            self.megatron_offloader.offload_optimizer()
        if self.grad_offload:
            self.megatron_offloader.offload_grad()
        torch.cuda.empty_cache()

def replace_state_dict_name(state_dict, vllm_dict, arch=None):
    params_mapping = [
        # (megatron core gpt model name, vllm model name)
        ("embedding.word_embeddings", "model.embed_tokens"),
        ("self_attention.linear_qkv", "self_attn.qkv_proj"),
        ("self_attention.linear_proj", "self_attn.o_proj"),
        ("input_layernorm", "input_layernorm"),
        ("pre_mlp_layernorm", "post_attention_layernorm"),
        ("mlp.linear_fc1", "mlp.gate_up_proj"),
        ("mlp.linear_fc2", "mlp.down_proj"),
        ("decoder.final_layernorm", "model.norm"),
        ("output_layer", "lm_head"),
        # Deepseek add
        ("self_attention.linear_qb", "self_attn.q_b_proj"),
        ("self_attention.linear_kvb", "self_attn.kv_b_proj"),
        ("mlp.router.weight", "mlp.gate.weight"),
        ("mlp.router.expert_bias", "mlp.gate.e_score_correction_bias"),
        ("mlp.shared_experts.linear_fc1", "mlp.shared_experts.gate_up_proj"),
        ("mlp.shared_experts.linear_fc2", "mlp.shared_experts.down_proj"),
        ("mlp.experts.weight1", "mlp.experts.w13_weight"),
        ("mlp.experts.weight2", "mlp.experts.w2_weight"),
        ("self_attention.q_layernorm", "self_attn.q_a_layernorm"),
        ("self_attention.k_layernorm", "self_attn.kv_a_layernorm"),
    ]


    new_state_dict = {}
    for name, loaded_weight in state_dict.items():
        if "_extra_state" in name:
            continue
        if "Deepseek" in arch:
            name = _replace_name_m2v_deepseek(name, params_mapping)
        else:
            name = _replace_name_m2v(name, params_mapping)

        # the router bias in raw weight in fp32
        if "e_score_correction_bias" in name:
            loaded_weight = loaded_weight.to(vllm_dict[name].dtype)

        # to adapter 'copy_' in megatron weight loader to save memory
        if "mlp.experts" in name:
            loaded_weight = loaded_weight.view(vllm_dict[name].shape)

        new_state_dict[name] = loaded_weight
    return new_state_dict
