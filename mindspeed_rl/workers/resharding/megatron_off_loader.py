from itertools import chain
from collections import defaultdict

import torch
import torch.distributed


class MegatronOffLoader:
    def __init__(self, megatron_model=None, optimizer=None, wrap_with_ddp=True, megatron_config=None, distributed_optimizer=None, float16_optimizer_with_float16_params=None):
        self.optimizer = optimizer
        self.model = megatron_model
        self.wrap_with_ddp = wrap_with_ddp
        self.megatron_config = megatron_config
        self.distributed_optimizer = distributed_optimizer
        self.float16_optimizer_with_float16_params = float16_optimizer_with_float16_params

        self.tensor_to_cpu_states_map = dict()

    def reuse_storage_of_distributed_optimizer_dp1(self):
        from mindspeed.op_builder import AlgorithmOpBuilder
        reuse_data_ptr = AlgorithmOpBuilder().load().reuse_data_ptr

        for i, buffer in enumerate(self.optimizer.buffers):
            shard_res_and_buffer_model_param = self.optimizer.shard_main_param_res_buffers[i]
            shard_main_param_int32_view_buffer = \
                self.optimizer.model_param_bucket_and_shard_main_param_int32_view_map[
                    shard_res_and_buffer_model_param]
            reuse_data_ptr(shard_main_param_int32_view_buffer, shard_res_and_buffer_model_param, 0)

        for model_fp16_params_this_group, shard_fp32_from_float16_group in zip(
                self.optimizer.model_float16_groups, self.optimizer.shard_fp32_from_float16_groups):
            for i, (model_param, shard_fp32_main_param) in enumerate(
                    zip(model_fp16_params_this_group, shard_fp32_from_float16_group)):
                gbuf_index, _, bucket_id = self.optimizer.model_param_gbuf_map[model_param]
                data_start_index, data_end_index, bucket_id = \
                    self.optimizer.buffers[gbuf_index].param_index_map[model_param]
                reuse_data_ptr(shard_fp32_from_float16_group[i],
                               self.optimizer.shard_main_param_res_buffers[gbuf_index],
                               data_start_index)

        for i, buffer in enumerate(self.optimizer.buffers):
            buffer_numel = buffer.param_data.numel()
            reuse_data_ptr(buffer.param_data, self.optimizer.shard_main_param_res_buffers[i],
                           buffer_numel)

    def reuse_storage_of_distributed_optimizer_dp2(self):
        from mindspeed.op_builder import AlgorithmOpBuilder
        reuse_data_ptr = AlgorithmOpBuilder().load().reuse_data_ptr

        data_parallel_world_size = torch.distributed.get_world_size(self.optimizer.data_parallel_group)
        data_parallel_rank = torch.distributed.get_rank(self.optimizer.data_parallel_group_gloo)
        for i, buffer in enumerate(self.optimizer.buffers):
            bucket_res_numel = 0
            for bucket in buffer.buckets:
                param_data_dp_numel = bucket.param_data.numel() // data_parallel_world_size
                shard_main_param_int32_view_bucket = \
                    self.optimizer.model_param_bucket_and_shard_main_param_int32_view_map[bucket.param_data]
                reuse_data_ptr(
                    shard_main_param_int32_view_bucket,
                    buffer.param_data,
                    (bucket_res_numel * data_parallel_world_size) // 2 + max(0,
                                                                             data_parallel_rank - 1) * param_data_dp_numel // 2)

                bucket_res_numel += param_data_dp_numel

        for model_fp16_params_this_group, shard_fp32_from_float16_group in zip(
                self.optimizer.model_float16_groups, self.optimizer.shard_fp32_from_float16_groups):
            for i, (model_param, shard_fp32_main_param) in enumerate(
                    zip(model_fp16_params_this_group, shard_fp32_from_float16_group)):
                world_range = self.optimizer._get_model_param_range_map(model_param)[
                    "gbuf_world_in_bucket"]
                gbuf_index, _, bucket_id = self.optimizer.model_param_gbuf_map[model_param]
                model_param_buffer = self.optimizer.buffers[gbuf_index].param_data
                bucket_offset_in_buffer = sum(
                    self.optimizer.bucket_num_groups[gbuf_index][:bucket_id]) // 2
                model_param_bucket = self.optimizer.buffers[gbuf_index].buckets[bucket_id].param_data
                model_param_bucket_numel_per_dp = model_param_bucket.numel() // data_parallel_world_size
                shard_fp32_param_bucket_offset = world_range.start if data_parallel_rank == 0 else \
                    world_range.start - model_param_bucket_numel_per_dp * (1 + data_parallel_rank) // 2
                shard_main_param_buffer_start = bucket_offset_in_buffer + shard_fp32_param_bucket_offset
                reuse_data_ptr(shard_fp32_from_float16_group[i], model_param_buffer,
                               shard_main_param_buffer_start)

    def reuse_storage_of_float16_optimizer_with_float16_params(self):
        from mindspeed.op_builder import AlgorithmOpBuilder
        reuse_data_ptr = AlgorithmOpBuilder().load().reuse_data_ptr

        for i, (float16_params_this_group, fp32_from_float16_group) in enumerate(
                zip(self.optimizer.float16_groups,
                    self.optimizer.fp32_from_float16_groups)):
            for j, (_, fp32_from_fp16_param) in enumerate(
                    zip(float16_params_this_group, fp32_from_float16_group)):
                res_float16_params_this_group = self.optimizer.res_float16_groups[i]
                float16_float32_params_this_group = self.optimizer.float16_float32_groups[i]
                int32_float32_params_this_group = self.optimizer.int32_float32_groups[i]

                reuse_data_ptr(float16_float32_params_this_group[j], fp32_from_float16_group[j], 0)
                reuse_data_ptr(int32_float32_params_this_group[j], fp32_from_float16_group[j], 0)
                reuse_data_ptr(res_float16_params_this_group[j], float16_float32_params_this_group[j], 0)
                reuse_data_ptr(float16_params_this_group[j], float16_float32_params_this_group[j], res_float16_params_this_group[j].numel())


    def offload_grad(self):
        for model in self.model:
            for buffer in chain(model.buffers, model.expert_parallel_buffers):
                self.swap_tensors_to_host(buffer.grad_data, copy_data=False)

    def onload_grad(self):
        for model in self.model:
            for buffer in chain(model.buffers, model.expert_parallel_buffers):
                self.swap_tensors_to_device(buffer.grad_data, copy_data=False)

    def offload_optimizer(self):
        if not (self.megatron_config.reuse_fp32_param and isinstance(self.optimizer,
                                                                     self.float16_optimizer_with_float16_params)):
            for param_group in self.optimizer.optimizer.param_groups:
                for param in param_group['params']:
                    param.data = param.data.to("cpu", non_blocking=False)

        self.optimizer.optimizer.state = self._move_to_device(self.optimizer.optimizer.state, "cpu")

        if self.megatron_config.reuse_fp32_param:
            if isinstance(self.optimizer, self.distributed_optimizer):
                data_parallel_world_size = torch.distributed.get_world_size(self.optimizer.data_parallel_group)
                if data_parallel_world_size != 1:
                    for i, _ in enumerate(self.optimizer.shard_main_param_res_buffers):
                        self.swap_tensors_to_host(self.optimizer.shard_main_param_res_buffers[i])


    def onload_optimizer(self):
        if not (self.megatron_config.reuse_fp32_param and isinstance(self.optimizer,
                                                                     self.float16_optimizer_with_float16_params)):
            for param_group in self.optimizer.optimizer.param_groups:
                for param in param_group['params']:
                    param.data = param.data.to(torch.cuda.current_device(), non_blocking=False)

        self.optimizer.optimizer.state = self._move_to_device(self.optimizer.optimizer.state,
                                                              torch.cuda.current_device())

        if self.megatron_config.reuse_fp32_param:
            if isinstance(self.optimizer, self.distributed_optimizer):
                data_parallel_world_size = torch.distributed.get_world_size(self.optimizer.data_parallel_group)

                if data_parallel_world_size != 1:
                    for i, _ in enumerate(self.optimizer.shard_main_param_res_buffers):
                        self.swap_tensors_to_device(self.optimizer.shard_main_param_res_buffers[i])

                    self.reuse_storage_of_distributed_optimizer_dp2()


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
            # 开启distributed_optimizer场景
            if isinstance(self.optimizer, self.distributed_optimizer):
                data_parallel_world_size = torch.distributed.get_world_size(self.optimizer.data_parallel_group)
                # 当开启reuse_fp32并且DP等于1时，res和model权重一起卸载
                if self.megatron_config.reuse_fp32_param and data_parallel_world_size == 1:
                    for i, _ in enumerate(self.optimizer.shard_main_param_res_buffers):
                        self.swap_tensors_to_host(self.optimizer.shard_main_param_res_buffers[i])
                else:
                    for model in self.model:
                        for buffer in chain(model.buffers, model.expert_parallel_buffers):
                            self.swap_tensors_to_host(buffer.param_data)
            # 关闭distributed_optimizer场景
            elif isinstance(self.optimizer, self.float16_optimizer_with_float16_params):
                # 开启reuse_fp32特性时，res和model权重统一卸载
                if self.megatron_config.reuse_fp32_param:
                    for fp32_from_float16_group in self.optimizer.fp32_from_float16_groups:
                        for i, fp32_from_fp16_param in enumerate(fp32_from_float16_group):
                            self.swap_tensors_to_host(fp32_from_float16_group[i])
                else:
                    for model in self.model:
                        for _, param in model.named_parameters():
                            self.swap_tensors_to_host(param)

        else:
            for item in self.model:
                item.to('cpu')

    def onload_param(self):
        if self.wrap_with_ddp:
            # 开启distributed_optimizer场景
            if isinstance(self.optimizer, self.distributed_optimizer):
                data_parallel_world_size = torch.distributed.get_world_size(self.optimizer.data_parallel_group)
                # 当开启reuse_fp32并且DP等于1时，res和model权重一起加载
                if self.megatron_config.reuse_fp32_param and data_parallel_world_size == 1:
                    for i, _ in enumerate(self.optimizer.shard_main_param_res_buffers):
                        self.swap_tensors_to_device(self.optimizer.shard_main_param_res_buffers[i])

                    self.reuse_storage_of_distributed_optimizer_dp1()
                else:
                    for model in self.model:
                        for buffer in chain(model.buffers, model.expert_parallel_buffers):
                            self.swap_tensors_to_device(buffer.param_data)
            # 关闭distributed_optimizer场景
            elif isinstance(self.optimizer, self.float16_optimizer_with_float16_params):
                # 开启reuse_fp32特性时，res和model权重统一加载
                if self.megatron_config.reuse_fp32_param:
                    for fp32_from_float16_group in self.optimizer.fp32_from_float16_groups:
                        for i, fp32_from_fp16_param in enumerate(fp32_from_float16_group):
                            self.swap_tensors_to_device(fp32_from_float16_group[i])

                    self.reuse_storage_of_float16_optimizer_with_float16_params()
                else:
                    for model in self.model:
                        for _, param in model.named_parameters():
                            self.swap_tensors_to_device(param)

        else:
            for item in self.model:
                item.to(torch.cuda.current_device())

    def swap_tensors_to_host(self, tensor, copy_data=True):
        if tensor not in self.tensor_to_cpu_states_map:
            self.tensor_to_cpu_states_map[tensor] = torch.empty_like(tensor, device='cpu')
        if tensor.storage().size() != 0:
            if copy_data:
                cpu_state = self.tensor_to_cpu_states_map[tensor]
                with torch.no_grad():
                    cpu_state.copy_(tensor, non_blocking=False)
            tensor.storage().resize_(0)

    def swap_tensors_to_device(self, tensor, copy_data=True):
        if tensor.storage().size() == 0:
            cpu_state = self.tensor_to_cpu_states_map[tensor]
            tensor.storage().resize_(cpu_state.storage().size())
            if copy_data:
                with torch.no_grad():
                    tensor.copy_(cpu_state, non_blocking=False)