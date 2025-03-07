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
Megatron Hybrid Engine:
- During training, only the current pp stage holds the parameters
- Before inference, broadcast the parameters of the current pp rank to all other pp ranks (all pp ranks holds all the parameters)
- Bind the parameters to the inference engine
- Do inference in tp. pp is treated as additional dp
- After inference, all the parameters that doesn't belong to this pp rank is freed.
"""

from collections import defaultdict
import torch
import torch.distributed

from mindspeed_rl.workers.resharding.vllm_weight_container import MegatronStyleVllmWeightContainer

from vllm import LLM


class MegatronShardingManager():

    def __init__(
            self,
            inference_engine: LLM,
            optimizer,
            optimizer_offload=True,
            grad_offload=False,
            enable_validate=False,
            megatron_model=None,
            model_config=None,
            infer_tensor_parallel_size=None,
            infer_pipeline_parallel_size=None,
            infer_expert_parallel_size=None,
            num_layer_list=None,
            tp_split_expert=None,
            parallel_state=None,
    ):
        self.inference_engine = inference_engine
        self.optimizer = optimizer

        self.parallel_state = parallel_state
        self.tp_split_expert = tp_split_expert
        self.num_layer_list = num_layer_list
        self.infer_expert_parallel_size = infer_expert_parallel_size
        self.infer_pipeline_parallel_size = infer_pipeline_parallel_size
        self.infer_tensor_parallel_size = infer_tensor_parallel_size
        self.model_config = model_config
        self.megatron_model = megatron_model

        self.vllm_weight_container = MegatronStyleVllmWeightContainer(
            megatron_model=self.megatron_model,
            vllm_model=self.inference_engine.llm.llm_engine.model_executor.driver_worker.worker.model_runner.model,
            model_config=self.model_config,
            infer_tensor_parallel_size=self.infer_tensor_parallel_size,
            infer_pipeline_parallel_size=self.infer_pipeline_parallel_size,
            infer_expert_parallel_size=self.infer_expert_parallel_size,
            num_layer_list=self.num_layer_list,
            tp_split_expert=self.tp_split_expert,
            parallel_state=self.parallel_state)

        self.optimizer_offload = optimizer_offload
        self.grad_offload = grad_offload
        self.enable_validate = enable_validate

    def __enter__(self):
        self.reshard_to_infer_mode()

    def __exit__(self, exc_type, exc_value, traceback):
        self.reshard_to_train_mode()

    def reshard_to_train_mode(self):
        # self.module.reshard_to_train_mode(self.enable_validate)
        # self.inference_engine.sync_model_weights(params)
        # TODO:del vllm model weights instead of offload
        self.inference_engine.offload_model_weights()

        self.param_move_to_cuda()
        if self.optimizer_offload:
            self.optimizer_move_to_cuda()


        # add empty cache after each compute
        torch.cuda.empty_cache()

    def reshard_to_infer_mode(self):
        if self.optimizer_offload:
            self.optimizer_move_to_cpu()
        infer_params = self.vllm_weight_container.get_infer_params()
        self.inference_engine.sync_model_weights(infer_params, load_format='megatron')
        self.param_move_to_cpu()

    def _move_to_device(self, data, device):
        if isinstance(data, defaultdict):
            return defaultdict(data.default_factory,
                               {key: self._move_to_device(value, device) for key, value in data.items()})
        elif isinstance(data, dict):
            return {key: self._move_to_device(value, device) for key, value in data.items()}
        elif isinstance(data, torch.Tensor):
            return data.to(device, non_blocking=True)
        else:
            return data

    def param_move_to_cpu(self):
        for param_group in self.optimizer.optimizer.param_groups:
            for param in param_group['params']:
                param.data = param.data.to("cpu", non_blocking=True)

    def optimizer_move_to_cpu(self):
        self.optimizer.optimizer.state = self._move_to_device(self.optimizer.optimizer.state, "cpu")

    def param_move_to_cuda(self):
        for param_group in self.optimizer.optimizer.param_groups:
            for param in param_group['params']:
                param.data = param.data.to(torch.cuda.current_device(), non_blocking=True)

    def optimizer_move_to_cuda(self):
        self.optimizer.optimizer.state = self._move_to_device(self.optimizer.optimizer.state,
                                                              torch.cuda.current_device())