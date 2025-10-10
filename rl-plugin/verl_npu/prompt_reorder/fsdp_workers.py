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
The main entry point to run the PPO algorithm
"""

import datetime
import logging
import os

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.distributed.device_mesh import init_device_mesh

from verl import DataProto
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import (
    get_device_id,
    get_device_name,
    get_nccl_backend,
)
from verl.utils.flops_counter import FlopsCounter
from verl.utils.fs import copy_to_local
from verl.utils.fsdp_utils import (
    fsdp_version,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
)
from verl.utils.import_utils import import_external_libs
from verl.utils.profiler import DistProfiler, DistProfilerExtension, log_gpu_memory_usage
from verl.workers.config import FSDPEngineConfig
from verl.workers.sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager
from verl.workers.fsdp_workers import ActorRolloutRefWorker

from verl_npu.core import NPUPatchHelper

# logger = logging.getLogger(__file__)
# logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# device_name = get_device_name()


class ActorRolloutRefWorkerPatch(NPUPatchHelper[ActorRolloutRefWorker]):

    def __init__(self, config: DictConfig, role: str, **kwargs):
        Worker.__init__(self)

        self.config = config
        self.profile_option = kwargs.get("profile_option", None)
        import torch.distributed

        if not torch.distributed.is_initialized():
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            torch.distributed.init_process_group(
                backend=f"cpu:gloo,{get_device_name()}:{get_nccl_backend()}",
                rank=rank,
                world_size=world_size,
                timeout=datetime.timedelta(
                    seconds=self.config.get("nccl_timeout", 600)),
                init_method=os.environ.get("DIST_INIT_METHOD", None),
            )

        # build device mesh for FSDP
        world_size = torch.distributed.get_world_size()
        # TODO(sgm): support FSDP hybrid shard for larger model
        self.device_mesh = create_device_mesh(
            world_size=world_size,
            fsdp_size=self.config.actor.fsdp_config.fsdp_size)

        # build device mesh for Ulysses Sequence Parallel
        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.actor.get(
            "ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(
                device_name,
                mesh_shape=(dp, self.ulysses_sequence_parallel_size),
                mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(
            self.ulysses_device_mesh)
        self._lora_rank = self.config.model.get("lora_rank", 0)
        self._is_lora = self._lora_rank > 0

        self.role = role
        assert self.role in [
            "actor", "rollout", "ref", "actor_rollout", "actor_rollout_ref",
            "predictor"
        ]

        self._is_actor = self.role in [
            "actor", "actor_rollout", "actor_rollout_ref", "predictor"
        ]
        self._is_rollout = self.role in [
            "rollout", "actor_rollout", "actor_rollout_ref"
        ]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]
        self._is_predictor = self.role in ["predictor"]  # 新增这行

        # TODO(haibin.lin):
        # As of now the type of config is DictConfig, if we assign config.profiler with ProfilerConfig,
        # it will actually convert the ProfilerConfig dataclass back to a DictConfig.
        # We can still use ProfilerConfig for testing purpose (tests/utils/test_nvtx_profile.py)
        # as they provides DictConfig-like interface
        # The benefit of creating the dataclass config is to perform validation during __post_init__
        profiler_config = omega_conf_to_dataclass(config.get("profiler"))
        DistProfilerExtension.__init__(
            self,
            DistProfiler(rank=self.rank,
                         config=profiler_config,
                         option=self.profile_option))

        self._is_offload_param = False
        self._is_offload_optimizer = False
        if self._is_actor:
            self._is_offload_param = self.config.actor.fsdp_config.get(
                "param_offload", False)
            self._is_offload_optimizer = self.config.actor.fsdp_config.get(
                "optimizer_offload", False)
        elif self._is_ref:
            # TODO: it seems that manual offload is slowly than FSDP offload
            self._is_offload_param = self.config.ref.fsdp_config.get(
                "param_offload", False)

        # normalize config
        if self._is_actor:
            self.config.actor.ppo_mini_batch_size *= self.config.rollout.n
            self.config.actor.ppo_mini_batch_size //= self.device_mesh.size(
            ) // self.ulysses_sequence_parallel_size
            assert self.config.actor.ppo_mini_batch_size > 0, (
                f"ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than 0 after "
                f"normalization")
            # micro bsz
            if self.config.actor.ppo_micro_batch_size is not None:
                self.config.actor.ppo_micro_batch_size //= (
                    self.device_mesh.size() //
                    self.ulysses_sequence_parallel_size)
                self.config.actor.ppo_micro_batch_size_per_gpu = self.config.actor.ppo_micro_batch_size

            if self.config.actor.ppo_micro_batch_size_per_gpu is not None:
                assert self.config.actor.ppo_mini_batch_size % self.config.actor.ppo_micro_batch_size_per_gpu == 0, (
                    f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be divisible by "
                    f"ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"
                )
                assert self.config.actor.ppo_mini_batch_size // self.config.actor.ppo_micro_batch_size_per_gpu > 0, (
                    f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than "
                    f"ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"
                )

        # normalize rollout config
        if self._is_rollout and self.config.rollout.log_prob_micro_batch_size is not None:
            self.config.rollout.log_prob_micro_batch_size //= (
                self.device_mesh.size() // self.ulysses_sequence_parallel_size)
            self.config.rollout.log_prob_micro_batch_size_per_gpu = self.config.rollout.log_prob_micro_batch_size
        # normalize ref config
        if self._is_ref and self.config.ref.log_prob_micro_batch_size is not None:
            self.config.ref.log_prob_micro_batch_size //= self.device_mesh.size(
            ) // self.ulysses_sequence_parallel_size
            self.config.ref.log_prob_micro_batch_size_per_gpu = self.config.ref.log_prob_micro_batch_size

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        from verl.workers.actor import DataParallelPPOActor

        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))

        override_model_config = OmegaConf.to_container(
            OmegaConf.create(self.config.model.get("override_config", {})))
        use_remove_padding = self.config.model.get("use_remove_padding", False)
        use_shm = self.config.model.get("use_shm", False)
        use_fused_kernels = self.config.model.get("use_fused_kernels", False)

        if self._is_actor or self._is_rollout:
            # we need the model for actor and rollout
            if self._is_actor:
                optim_config = self.config.actor.optim
                fsdp_config = omega_conf_to_dataclass(
                    self.config.actor.fsdp_config)
            else:
                optim_config = None
                fsdp_config = FSDPEngineConfig()

            local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            (
                self.actor_module_fsdp,
                self.actor_optimizer,
                self.actor_lr_scheduler,
                self.actor_model_config,
            ) = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=fsdp_config,
                optim_config=optim_config,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                enable_gradient_checkpointing=self.config.model.get(
                    "enable_gradient_checkpointing", False),
                trust_remote_code=self.config.model.get(
                    "trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="actor",
                enable_activation_offload=self.config.model.get(
                    "enable_activation_offload", False),
            )

            # get the original unwrapped module
            if fsdp_version(self.actor_module_fsdp) == 1:
                self.actor_module = self.actor_module_fsdp._fsdp_wrapped_module

            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.actor_module_fsdp)
                log_gpu_memory_usage("After offload actor model during init",
                                     logger=logger)

            if self._is_offload_optimizer:
                offload_fsdp_optimizer(optimizer=self.actor_optimizer)
                log_gpu_memory_usage(
                    "After offload actor optimizer during init", logger=logger)

        if self._is_actor:
            actor_cfg = omega_conf_to_dataclass(self.config.actor)
            self.actor = DataParallelPPOActor(
                config=actor_cfg,
                actor_module=self.actor_module_fsdp,
                actor_optimizer=self.actor_optimizer)

        if self._is_rollout:
            self.rollout, self.rollout_sharding_manager = self._build_rollout(
                trust_remote_code=self.config.model.get(
                    "trust_remote_code", False))

        if self._is_ref:
            ref_model_path = self.config.model.path
            ref_model = self.config.ref.get("model", None)
            if ref_model is not None:
                ref_model_path = ref_model.get("path", self.config.model.path)

            if self.rank == 0:
                print("reference model:", ref_model_path)
            local_path = copy_to_local(ref_model_path, use_shm=use_shm)
            self.ref_module_fsdp = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=omega_conf_to_dataclass(
                    self.config.ref.fsdp_config),
                optim_config=None,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                trust_remote_code=self.config.model.get(
                    "trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="ref",
            )[0]
            OmegaConf.set_struct(self.config.ref, True)
            with open_dict(self.config.ref):
                self.config.ref.use_remove_padding = use_remove_padding
                self.config.ref.use_fused_kernels = use_fused_kernels
            self.ref_policy = DataParallelPPOActor(
                config=self.config.ref, actor_module=self.ref_module_fsdp)


# 在这里添加 predictor 初始化  by mengxuan li
        if self._is_predictor:
            # 复用 actor 的模型和权重，但创建独立的 predictor scorer
            predictor_cfg = omega_conf_to_dataclass(
                self.config.actor)  # 使用 actor 配置
            self.predictor = DataParallelPPOActor(
                config=predictor_cfg,
                actor_module=self.actor_module_fsdp,  # 复用相同的模型权重  
                actor_optimizer=None  # predictor 不需要优化器  
            )

        if self._is_actor:
            self.flops_counter = FlopsCounter(self.actor_model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=self.actor.actor_optimizer,
                lr_scheduler=self.actor_lr_scheduler,
                processing_class=self.processor
                if self.processor is not None else self.tokenizer,
                checkpoint_config=self.config.actor.checkpoint,
            )

        if not self._is_actor and self._is_rollout:
            # If ActorRolloutRefWorker is initialized as a standalone rollout,
            # create a checkpoint manager for FSDP model to allow loading FSDP checkpoints for rollout.

            checkpoint_contents = OmegaConf.create({
                "load_contents": ["model"],
                "save_contents": []
            })
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=None,
                lr_scheduler=None,
                processing_class=self.processor
                if self.processor is not None else self.tokenizer,
                checkpoint_config=checkpoint_contents,
            )

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    @DistProfiler.annotate(color="purple", role="predictor_compute_score")
    def compute_predictor_score(self, data: DataProto):
        assert self._is_predictor

        # 处理参数卸载（如果启用）
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        data = data.to(get_device_id())
        micro_batch_size = self.config.ref.log_prob_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["temperature"] = self.config.rollout.temperature
        data.meta_info[
            "max_token_len"] = self.config.ref.log_prob_max_token_len_per_gpu
        data.meta_info[
            "use_dynamic_bsz"] = self.config.ref.log_prob_use_dynamic_bsz

        # 获取 rollout.n 参数
        n = self.config.rollout.n
        batch_size = data.batch["input_ids"].shape[0]

        # 只处理每 n 个样本中的第一个（假设它们是重复的）
        sample_indices = list(range(0, batch_size, n))

        # Sample both tensor and non-tensor data
        sampled_non_tensors = {}
        for key, val in data.non_tensor_batch.items():
            if isinstance(val, np.ndarray):
                sampled_non_tensors[key] = val[sample_indices]
            else:
                sampled_non_tensors[key] = val

        # 创建采样后的数据
        sampled_data = DataProto.from_dict(
            {
                "input_ids": data.batch["input_ids"][sample_indices],
                "attention_mask": data.batch["attention_mask"][sample_indices],
                "position_ids": data.batch["position_ids"][sample_indices]
            },
            non_tensors=sampled_non_tensors)

        sampled_data.meta_info = data.meta_info.copy()

        with self.ulysses_sharding_manager:
            sampled_data = self.ulysses_sharding_manager.preprocess_data(
                sampled_data
            )  # 改成 data ， 相当于所有的 prompt 都跑一遍    执行了在一个DP域内进行allgather
            sampled_scores = self.predictor.compute_predictor_score(
                data=sampled_data)

        # 将分数复制到所有对应的样本
        predictor_scores = torch.zeros(batch_size,
                                       device=sampled_scores.device,
                                       dtype=sampled_scores.dtype)
        for i, sample_idx in enumerate(sample_indices):
            # 将第 i 个采样分数复制到对应的 n 个位置
            start_idx = sample_idx
            end_idx = min(sample_idx + n, batch_size)
            predictor_scores[start_idx:end_idx] = sampled_scores[i]

        output = DataProto.from_dict(
            tensors={"predictor_scores": predictor_scores})
        output = output.to("cpu")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_predictor(self, gen_batch: DataProto, full_batch: DataProto):
        """微调预测头，使用 LISTMLE 损失"""
        assert self._is_predictor

        # 处理参数卸载（如果启用）
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        # Move both batches to device
        gen_batch = gen_batch.to(get_device_id())
        full_batch = full_batch.to(get_device_id())

        # 获取 rollout.n 参数
        n = self.config.rollout.n
        batch_size = gen_batch.batch["input_ids"].shape[0]

        # 计算所有 response lengths
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        all_response_lengths = (full_batch.batch["responses"]
                                != pad_token_id).sum(dim=1)

        # 采样 prompt 数据（每 n 个取第一个）
        prompt_sample_indices = list(range(0, batch_size, n))

        # 对于 response lengths，从每组中选择最长的
        # 使用 reshape + topk 选择每组中的最大长度
        all_response_lengths_reshaped = all_response_lengths.view(
            -1, n)  # [batch_size//n, n]
        # print(f'responselength{all_response_lengths_reshaped}')
        sampled_response_lengths, _ = torch.topk(all_response_lengths_reshaped,
                                                 k=1,
                                                 dim=1)
        print(f'uniqueresponselength{sampled_response_lengths}')
        # sampled_response_lengths = sampled_response_lengths.squeeze(-1)  # [batch_size//n]

        # Sample non-tensor data to match the reduced batch size
        sampled_non_tensors = {}
        for key, val in gen_batch.non_tensor_batch.items():
            if isinstance(val, np.ndarray):
                sampled_non_tensors[key] = val[prompt_sample_indices]
            else:
                sampled_non_tensors[key] = val

        # Create predictor_batch combining sampled gen_batch with max response lengths
        predictor_batch = DataProto.from_dict(
            {
                # Use sampled gen_batch for hidden state generation (prompt only)
                "input_ids":
                gen_batch.batch["input_ids"][prompt_sample_indices],
                "attention_mask":
                gen_batch.batch["attention_mask"][prompt_sample_indices],
                "position_ids":
                gen_batch.batch["position_ids"][prompt_sample_indices],
                # Add max response lengths as training targets
                "response_lengths":
                sampled_response_lengths
            },
            non_tensors=sampled_non_tensors)

        # Set meta info for processing
        micro_batch_size = self.config.ref.log_prob_micro_batch_size_per_gpu
        predictor_batch.meta_info["micro_batch_size"] = micro_batch_size
        predictor_batch.meta_info[
            "temperature"] = self.config.rollout.temperature
        predictor_batch.meta_info[
            "max_token_len"] = self.config.ref.log_prob_max_token_len_per_gpu
        predictor_batch.meta_info[
            "use_dynamic_bsz"] = self.config.ref.log_prob_use_dynamic_bsz

        with self.ulysses_sharding_manager:
            predictor_batch = self.ulysses_sharding_manager.preprocess_data(
                predictor_batch)
            metrics = self.predictor.update_predictor(data=predictor_batch)
            output = DataProto.from_dict(meta_info={"metrics": metrics})
            output = self.ulysses_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # 处理参数卸载（如果启用）
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

        return output
