# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.

import time
import os
import dataclasses
import copy
import gc
from typing import Callable
import threading

import ray
from torch import nn
import random
import torch
import numpy as np
from transformers import AutoConfig

from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.utils.optimizer_module import OptimizerConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.config_cls.generate_config import GenerateConfig
from mindspeed_rl.config_cls.mindstudio_config import ProfilerConfig, MsprobeConfig
from mindspeed_rl.models.actor_rollout_hybrid import ActorRolloutHybrid
from mindspeed_rl.models.rollout.vllm_engine import VLLMInferEngine
from mindspeed_rl.utils.tokenizer import BaseTokenizer
from mindspeed_rl.utils.utils import MsProbe
from mindspeed_rl.workers.base_worker import BaseWorker
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.workers.resharding.megatron_sharding_manager import MegatronShardingManager, MegatronOffLoader
from mindspeed_rl.utils.utils import (num_floating_point_operations, get_attr_wrapped_model, mstx_timer_decorator,
                                      profiler_start, profiler_step, is_multimodal, replace_torch_compile)
from mindspeed_rl.utils.pad_process import remove_padding_and_split_to_list, truncate_rows


logger = Loggers('actor_hybrid_worker')


class ActorHybridWorkerBase(BaseWorker):
    """
    ActorHybridWorker class. This class implements the hybrid worker logic for training and inference.

    Args:
        megatron_config: MegatronConfig Configuration for Megatron-LM (e.g., model parallelism settings).
        rl_config: RLConfig Configuration for reinforcement learning (e.g., PPO settings).
        generate_config: GenerateConfig Configuration for generation/inference (e.g., vLLM settings).
        model_provider: Callable Function to provide the model instance.
        initialize_func: Callable Function to initialize the model and environment.
        tokenizer: BaseTokenizer = None Object to retrieve the tokenizer.
        get_megatron_module: Callable = megatron_module from get_megatron_module.
        profiler_config: ProfilerConfig, Configuration for profiling.
        msprobe_config: MsprobeConfig, Configuration for msprobe.
        **kwargs: Additional parameters for base class argument passing.
    """

    def __init__(
            self,
            megatron_config: MegatronConfig,
            rl_config: RLConfig,
            generate_config: GenerateConfig,
            model_provider: Callable,
            initialize_func: Callable,
            tokenizer: BaseTokenizer = None,
            get_megatron_module: Callable = None,
            profiler_config: ProfilerConfig = None,
            msprobe_config: MsprobeConfig = None,
            **kwargs
    ):
        super().__init__(
            megatron_config,
            rl_config,
            generate_config,
            model_provider=model_provider,
            initialize_func=initialize_func,
            tokenizer=tokenizer,
            get_megatron_module=get_megatron_module,
            profiler_config=profiler_config,
            msprobe_config=msprobe_config,
            **kwargs
        )

        self.num_floating_point_operations_so_far = 0
        self.actor_hybrid = None
        self.actor_offloader = None
        self.actor_profiler = None
        self.prof_iteration = 1

    def initialize(self):
        self.setup_distributed_rank()
        self.model, self.optimizer, self.opt_param_scheduler = self._build_model_optimizer()
        self._set_no_sync_func()
        self.actor_offloader = MegatronOffLoader(self.model, self.optimizer)
        if self.generate_config.offload_train_optimizer:
            self.actor_offloader.offload_optimizer()
        if self.generate_config.offload_train_grad:
            self.actor_offloader.offload_grad()
        if self.generate_config.offload_train_param:
            self.actor_offloader.offload_param()
        with replace_torch_compile():
            self.inference_model = self._build_rollout()
        self.sharding_manager = self._build_sharding_manager()
        megatron_module = self.get_megatron_module()

        if self.generate_config.offload_train_param:
            self.actor_offloader.onload_param()

        self.actor_hybrid = ActorRolloutHybrid(
            self.model,
            optimizer=self.optimizer,
            opt_param_scheduler=self.opt_param_scheduler,
            inference_model=self.inference_model,
            sharding_manager=self.sharding_manager,
            beta=self.rl_config.beta,
            mini_batch_size_per_dp=self.rl_config.mini_batch_size
                                   // self.parallel_state.get_data_parallel_world_size(),
            epochs=self.rl_config.epochs,
            shuffle_mini_batch=self.rl_config.shuffle_mini_batch,
            generate_config=self.generate_config,
            stage=self.megatron_config.stage,
            forward_backward_func=self.forward_backward_func,
            clip_ratio=self.rl_config.clip_ratio,
            micro_batch_size=self.megatron_config.micro_batch_size,
            use_dynamic_bsz=self.rl_config.use_dynamic_bsz,
            max_packing_token_size=self.rl_config.max_packing_token_size,
            use_remove_padding=self.rl_config.use_remove_padding,
            set_actual_seq_len=megatron_module['set_actual_seq_len'],
            context_parallel_algo=self.megatron_config.context_parallel_algo,
            context_parallel_size=self.megatron_config.context_parallel_size,
            entropy_coeff=self.rl_config.entropy_coeff,
            kl_penalty=self.rl_config.kl_penalty,
            temperature=self.generate_config.sampling_config["temperature"]
        )
        self.empty_cache()
        self.actor_profiler = profiler_start(self.profiler_config, self.profiler_config.role)
        MsProbe.config_init(self.msprobe_config)

    def init_transfer_dock(self, td, mm_td):
        self.td = td
        self.mm_td = mm_td
        self.empty_cache()

    def get_iteration(self):
        if self.rl_config.ras_flag is not True:
            return self.args.iteration

        tracker_filename = os.path.join(self.megatron_config.load, 'latest_checkpointed_iteration.txt')
        if not os.path.exists(tracker_filename):
            return self.args.iteration
        with open(tracker_filename, 'r') as f:
            meta_string = f.read().strip()
            try:
                iteration = int(meta_string)
            except ValueError:
                return self.args.iteration
        logger.info(f"get iteration: {iteration - 1}")
        return iteration - 1

    def get_consumed_train_samples(self):
        return self.args.consumed_train_samples

    @mstx_timer_decorator
    def update(self, kl_ctrl=None, skip_actor_log_prob=False):
        if skip_actor_log_prob:
            self.sharding_manager.enter_forward_mode()
        start_sharding_enter_train = time.time()
        self.sharding_manager.enter_train_mode()
        sharding_train_interval = time.time() - start_sharding_enter_train

        self.args.curr_iteration = self.iteration

        experience_consumer_stage = 'actor_train'

        experience_columns = ['responses', 'advantages', 'old_log_prob',
                             'ref_log_prob', 'input_ids', 'response_length', 'prompt_length']
        if is_multimodal():
            experience_columns.extend(['attention_mask', 'position_ids'])

        if self.rl_config.use_integrated_worker:
            experience_count = (
                self.megatron_config.global_batch_size //
                self.parallel_state.get_data_parallel_world_size()
            )
        else:
            experience_count = self.rl_config.actor_update_dispatch_size

        if skip_actor_log_prob:
            experience_columns.remove('old_log_prob')

        #get lr
        learning_rate = None
        for param_group in self.optimizer.param_groups:
            learning_rate = param_group['lr']
        ray.get(self.td.update_metrics.remote(key='grpo/lr', value=learning_rate))
        sorted_indexes = self.get_dp_range_indexes(experience_count,
                                                   use_vllm=False) if self.rl_config.guarantee_order else None
        actor_update_profiler = profiler_start(self.profiler_config, role="actor_update",
                                               profiler_iteration=self.prof_iteration)
        MsProbe.debugger_start(self.model[0], tag='actor_update')
        start_time_defined = False

        while self.all_consumed(experience_consumer_stage, sorted_indexes) > 0:
            batch_data, index = self.dispatch_transfer_dock_data(experience_consumer_stage,
                                                                 experience_columns,
                                                                 experience_count,
                                                                 self.megatron_config.tensor_model_parallel_size,
                                                                 self.megatron_config.context_parallel_size,
                                                                 self.megatron_config.context_parallel_algo,
                                                                 indexes=sorted_indexes.pop(
                                                                     0) if self.rl_config.guarantee_order else None,
                                                                 get_n_samples=False,
                                                                 stage_tag="update")
            if not start_time_defined:
                start_time = time.time()
                start_time_defined = True
            if batch_data and index:
                metrics = self.actor_hybrid.update_actor(batch_data, kl_ctrl)

                self.args.consumed_train_samples += self.megatron_config.global_batch_size // self.rl_config.n_samples_per_prompt
                self.num_floating_point_operations_so_far += num_floating_point_operations(self.args,
                                                                                           self.megatron_config.global_batch_size)
                if self.parallel_state.is_pipeline_last_stage(ignore_virtual=True) and self.parallel_state.get_tensor_model_parallel_rank() == 0 and self.parallel_state.get_context_parallel_rank() == 0:
                    ray.get(self.td.update_metrics.remote(value=metrics, cumulate=True))
                    ray.get(
                        self.td.update_metrics.remote(
                            "timing/update",
                            value=[round(time.time(), 4), round(start_time, 4)],
                            cumulate=True
                        )
                    )

        self.iteration += 1
        profiler_step(actor_update_profiler)
        MsProbe.debugger_stop(tag='actor_update')
        MsProbe.step()
        self.prof_iteration += 1
        start_sharding_exit_train = time.time()
        self.sharding_manager.exit_train_mode()
        sharding_train_interval += (time.time() - start_sharding_exit_train)
        ray.get(
            self.td.update_metrics.remote(
                "timing/resharding_to_train",
                value=[sharding_train_interval],
                cumulate=True
            )
        )
        profiler_step(self.actor_profiler)

    def get_checkpoint_name(self, checkpoints_path, iteration,
                            pipeline_parallel=None,
                            tensor_rank=None, pipeline_rank=None,
                            expert_parallel=None, expert_rank=None):
        directory = 'iter_{:07d}'.format(iteration)
        # Use both the tensor and pipeline MP rank.
        if pipeline_parallel is None:
            pipeline_parallel = (self.parallel_state.get_pipeline_model_parallel_world_size() > 1)
        if tensor_rank is None:
            tensor_rank = self.parallel_state.get_tensor_model_parallel_rank()
        if pipeline_rank is None:
            pipeline_rank = self.parallel_state.get_pipeline_model_parallel_rank()
        if expert_parallel is None:
            expert_parallel = (self.parallel_state.get_expert_model_parallel_world_size() > 1)
        if expert_rank is None:
            expert_rank = self.parallel_state.get_expert_model_parallel_rank()

        if not pipeline_parallel:
            common_path = os.path.join(checkpoints_path, directory, f'mp_rank_{tensor_rank:02d}')
        else:
            common_path = os.path.join(checkpoints_path, directory, f'mp_rank_{tensor_rank:02d}_{pipeline_rank:03d}')

        if expert_parallel:
            common_path = common_path + f'_{expert_rank:03d}'

        return os.path.join(common_path, "model_optim_rng.pt")

    def generate_state_dict(self, args, model, iteration, optimizer, opt_param_scheduler, rng_state):
        # Arguments, iteration, and model.
        state_dict = {}
        state_dict['args'] = args
        state_dict['checkpoint_version'] = 3.0
        state_dict['iteration'] = iteration

        def recursive_to_cpu(obj, name: str):
            if isinstance(obj, torch.Tensor):
                return obj.cpu()
            elif isinstance(obj, dict):
                return {k: recursive_to_cpu(v, name) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [recursive_to_cpu(v, name) for v in obj]
            else:
                return obj

        npu_stat_dict_checkpoint = model.state_dict_for_save_checkpoint()
        state_dict['model'] = recursive_to_cpu(npu_stat_dict_checkpoint, 'model')

        if optimizer is not None:
            optim_stat_dict = optimizer.state_dict()
            state_dict['optimizer'] = recursive_to_cpu(optim_stat_dict, 'optim')

        if opt_param_scheduler is not None:
            param_stat_dict = opt_param_scheduler.state_dict()
            state_dict['opt_param_scheduler'] = recursive_to_cpu(param_stat_dict, "param")

        state_dict["rng_state"] = rng_state

        return state_dict

    def get_rng_state(self):
        """ collect rng state across data parallel ranks """
        from megatron.core import mpu, tensor_parallel

        args = self.args
        rng_state = {
            'random_rng_state': random.getstate(),
            'np_rng_state': np.random.get_state(),
            'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state(),
            'rng_tracker_states': tensor_parallel.get_cuda_rng_tracker().get_states()}

        rng_state_list = None
        if torch.distributed.is_initialized() and \
                mpu.get_data_parallel_world_size() > 1 and \
                args.data_parallel_random_init:
            rng_state_list = \
                [None for i in range(mpu.get_data_parallel_world_size())]
            torch.distributed.all_gather_object(
                rng_state_list,
                rng_state,
                group=mpu.get_data_parallel_group())
        else:
            rng_state_list = [rng_state]

        return rng_state_list

    @staticmethod
    def check_file_integrity(filename: str) -> int:
        max_wait_time = 300
        start_time = time.time()
        while True:
            try:
                if os.path.exists(filename) and os.path.getsize(filename) > 0:
                    with open(filename, 'rb') as f:
                        header = f.read(1024)
                        if b'PK\x03\x04' in header:
                            return 0
            except Exception as e:
                pass
            if time.time() - start_time > max_wait_time:
                logger.error(f"save checkpoint file {filename} failed")
                return 1
            time.sleep(0.1)

    @staticmethod
    def save_checkpoints_file(filename: str, state_dict):
        dirname = os.path.dirname(filename)
        os.makedirs(dirname, exist_ok=True)
        torch.save(state_dict, filename)

    @staticmethod
    def delete_directory(path: str):
        if not os.path.exists(path):
            return
        for root, directories, files in os.walk(path, topdown=False):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    os.remove(file_path)
                except Exception as e:
                    logger.error(f"delete file {file_path} failed")
            for directory in directories:
                dir_path = os.path.join(root, directory)
                try:
                    os.rmdir(dir_path)
                except Exception as e:
                    logger.error(f"delete directory {dir_path} failed")
        try:
            os.rmdir(path)
        except Exception as e:
            logger.error(f"delete directory {path} failed")

    def get_all_check_directories(self, iteration):
        dp_size = self._world_size // self.parallel_state.get_data_parallel_world_size()
        pp_size = self.parallel_state.get_pipeline_model_parallel_world_size()
        ep_size = self.parallel_state.get_expert_model_parallel_world_size()

        if pp_size > 1:
            if ep_size > 1:
                all_dir_names = [f"{self.args.save}/iter_{iteration:07d}/mp_rank_{i:02d}_{j:03d}_{k:03d}"
                                 for i in range(dp_size) for j in range(pp_size) for k in range(ep_size)]
            else:
                all_dir_names = [f"{self.args.save}/iter_{iteration:07d}/mp_rank_{i:02d}_{j:03d}"
                                 for i in range(dp_size) for j in range(pp_size)]
        else:
            if ep_size > 1:
                all_dir_names = [f"{self.args.save}/iter_{iteration:07d}/mp_rank_{i:02d}_{j:03d}"
                                 for i in range(dp_size) for j in range(ep_size)]
            else:
                all_dir_names = [f"{self.args.save}/iter_{iteration:07d}/mp_rank_{i:02d}"
                                 for i in range(dp_size)]

        return all_dir_names

    def check_all_dp_ckpt_files(self, iteration) -> bool:
        all_dir_names = self.get_all_check_directories(iteration)

        if self.megatron_config.use_distributed_optimizer is True:
            files = ["distrib_optim.pt", "model_optim_rng.pt"]
        else:
            files = ["model_optim_rng.pt"]

        max_wait_time = 300
        start_time = time.time()
        while True:
            success_flag = True
            for dir_name in all_dir_names:
                if not os.path.exists(dir_name):
                    success_flag = False
                    break

                for file in files:
                    file_name = os.path.join(dir_name, file)
                    try:
                        if not os.path.exists(file_name) or os.path.getsize(file_name) == 0:
                            success_flag = False
                            break
                        with open(file_name, 'rb') as f:
                            header = f.read(1024)
                            if b'PK\x03\x04' not in header:
                                success_flag = False
                                break
                    except Exception as e:
                        pass

            if success_flag:
                return True
            if time.time() - start_time > max_wait_time:
                return False
            time.sleep(0.1)

    def async_save_distribute_ckpt(self, distribute_optim, iteration: int):
        model_rng_checkpoint_name = self.get_checkpoint_name(self.args.save, iteration)
        if self.megatron_config.use_distributed_optimizer is True:
            distribute_optim_ckpt_name = os.path.join(os.path.dirname(model_rng_checkpoint_name), "distrib_optim.pt")
            logger.info(f"set checkpoint distribute optim name: {distribute_optim_ckpt_name}")
            self.save_checkpoints_file(distribute_optim_ckpt_name, distribute_optim)
            ckpt_files = [model_rng_checkpoint_name, distribute_optim_ckpt_name]
        else:
            ckpt_files = [model_rng_checkpoint_name]
        for ckpt_file in ckpt_files:
            if self.check_file_integrity(ckpt_file) != 0:
                return

        # write iteration result
        if self._rank == 0:
            if self.check_all_dp_ckpt_files(iteration) is not True:
                return

            tracker_filename = os.path.join(self.args.save, "latest_checkpointed_iteration.txt")
            with open(tracker_filename, 'w') as f:
                f.write(str(iteration))
            if (self.rl_config.save_checkpoint_count and
                    iteration > self.rl_config.save_checkpoint_count * self.megatron_config.save_interval):
                delete_iteration = iteration - self.rl_config.save_checkpoint_count * self.megatron_config.save_interval
                directory = os.path.join(self.args.save, 'iter_{:07d}'.format(delete_iteration))
                self.delete_directory(directory)
                logger.info(f"delete old checkpoint directory: {directory}")

    def async_save_model_rng_ckpt(self, iteration: int):
        model_rng_ckpt_name = self.get_checkpoint_name(self.args.save, iteration)
        logger.info(f"set checkpoint model_rng name: {model_rng_ckpt_name}")
        stat_dict = self.generate_state_dict(self.args, self.model[0], iteration,
                                             self.optimizer, self.opt_param_scheduler,  self.get_rng_state())
        stat_dict['num_floating_point_operations_so_far'] = self.num_floating_point_operations_so_far
        self.save_checkpoints_file(model_rng_ckpt_name, stat_dict)

    def construct_local_shards(self):
        optimizer = self.optimizer

        for gbuf_idx, gbuf_range_maps in enumerate(optimizer.gbuf_ranges):
            for _, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                buffer_numel_unpadded = optimizer.buffers[gbuf_idx].numel_unpadded
                for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    gbuf_world_numel = optimizer.buffers[gbuf_idx].buckets[bucket_idx].grad_data.numel()
                    gbuf_local_numel = gbuf_world_numel // optimizer.data_parallel_group_gloo.size()
                    gbuf_world_numel_unpadded = optimizer.buffers[gbuf_idx].buckets[bucket_idx].numel_unpadded

                    local_shards = {
                        key: torch.zeros((gbuf_local_numel,), dtype=torch.float32, device="cpu")
                        for key in ("param", "exp_avg", "exp_avg_sq")
                    }

                    # Build contiguous DP rank shards (for param + optim states).
                    for model_param, param_range_map in gbuf_range_map["param_map"].items():
                        group_index, group_order = optimizer.model_param_group_index_map[model_param]
                        main_param = optimizer.optimizer.param_groups[group_index]["params"][group_order]
                        optim_state = optimizer.optimizer.state[main_param]

                        tensors = {"param": main_param, **optim_state}
                        gbuf_local_start = param_range_map["gbuf_local"].start
                        gbuf_local_end = param_range_map["gbuf_local"].end

                        for key in local_shards:
                            local_shards[key][gbuf_local_start:gbuf_local_end].data.copy_(tensors[key].detach().cpu())

                    return local_shards, gbuf_world_numel, gbuf_world_numel_unpadded, buffer_numel_unpadded

    def cpu_gather_all_shards(self, local_shards, gbuf_world_numel, gbuf_world_numel_unpadded, buffer_numel_unpadded):
        optimizer = self.optimizer
        data_parallel_world_size = optimizer.data_parallel_group_gloo.size()
        data_parallel_group_gloo = optimizer.data_parallel_group_gloo
        data_parallel_rank = torch.distributed.get_rank(optimizer.data_parallel_group_gloo)
        data_parallel_global_ranks = torch.distributed.get_process_group_ranks(optimizer.data_parallel_group_gloo)
        gbuf_local_numel = gbuf_world_numel // optimizer.data_parallel_group_gloo.size()

        world_tensors = {}
        if data_parallel_rank == 0:
            world_tensors = {
                key: torch.zeros((buffer_numel_unpadded,), dtype=torch.float32, device="cpu")
                for key in ("param", "exp_avg", "exp_avg_sq")
            }
            world_tensors["numel_unpadded"] = buffer_numel_unpadded

        for key, send_tensor in local_shards.items():
            recv_tensors = [
                torch.zeros((gbuf_local_numel,), dtype=torch.float32, device="cpu")
                for _ in range(data_parallel_world_size)
            ] if data_parallel_rank == 0 else None

            torch.distributed.gather(
                send_tensor, recv_tensors, data_parallel_global_ranks[0], data_parallel_group_gloo
            )

            # Concatenate.
            if data_parallel_rank == 0:
                recv_tensors_concatenated = torch.cat(recv_tensors)
                end = gbuf_world_numel_unpadded
                world_tensors[key][0:end].copy_(recv_tensors_concatenated[:end])

        dtype_state = {}
        dtype_state[next(iter(optimizer.gbuf_ranges[0]))] = world_tensors
        state = {"buckets_coalesced": True}
        state[0] = dtype_state

        return state

    def async_gather_save_ckpt(self, iteration: int, local_shards, gbuf_world_numel,
                               gbuf_world_numel_unpadded, buffer_numel_unpadded):
        gathered_state = self.cpu_gather_all_shards(local_shards, gbuf_world_numel,
                                                    gbuf_world_numel_unpadded, buffer_numel_unpadded)
        if torch.distributed.get_rank(self.optimizer.data_parallel_group) == 0:
            self.async_save_distribute_ckpt(gathered_state, iteration)

    def async_cpu_gather_shards(self, iteration: int):
        (local_shards, gbuf_world_numel,
         gbuf_world_numel_unpadded, buffer_numel_unpadded) = self.construct_local_shards()

        thread_save = threading.Thread(target=self.async_gather_save_ckpt,
                                       args=(iteration, local_shards, gbuf_world_numel,
                                             gbuf_world_numel_unpadded, buffer_numel_unpadded, ))
        thread_save.start()

    def save_ckpt(self, iteration: int):
        rank_id = torch.distributed.get_rank(self.optimizer.data_parallel_group)
        if rank_id == 0:
            thread_save = threading.Thread(target=self.async_save_model_rng_ckpt, args=(iteration, ))
            thread_save.start()

        if self.rl_config.ras_flag is True:
            self.async_cpu_gather_shards(iteration)
            return

        distribute_dict = self.optimizer.get_parameter_state_dp_zero()
        # only rank 0 save ckpt
        if rank_id == 0:
            thread_save = threading.Thread(target=self.async_save_distribute_ckpt,
                                           args=(distribute_dict, iteration, ))
            thread_save.start()

    @mstx_timer_decorator
    def generate_sequences(self):
        start_sharding_enter_infer = time.time()
        self.sharding_manager.enter_infer_mode()
        sharding_infer_interval = time.time() - start_sharding_enter_infer

        experience_consumer_stage = 'actor_rollout'
        experience_columns = ['prompts', 'prompt_length']
        if is_multimodal():
            experience_columns.extend(['input_ids', 'input_ids_length'])

        experience_count = self.rl_config.actor_rollout_dispatch_size

        pad_token_id = self.tokenizer.pad if self.tokenizer.pad else self.tokenizer.eod
        sorted_indexes = self.get_dp_range_indexes(experience_count,
                                                   use_vllm=True) if self.rl_config.guarantee_order else None

        actor_generate_profiler = profiler_start(self.profiler_config, role="actor_generate",
                                                 profiler_iteration=self.prof_iteration)
        MsProbe.debugger_start(self.inference_model.model, tag='actor_generate_sequences')

        start_time_defined = False
        while self.all_consumed(experience_consumer_stage, sorted_indexes, use_vllm=True) > 0:
            batch_data, index = self.dispatch_transfer_dock_data(
                experience_consumer_stage,
                experience_columns,
                experience_count,
                tp_size=self.megatron_config.tensor_model_parallel_size,
                cp_size=self.megatron_config.context_parallel_size,
                cp_algo=self.megatron_config.context_parallel_algo,
                indexes=sorted_indexes.pop(0) if self.rl_config.guarantee_order else None,
                use_vllm=True,
                stage_tag="generate_sequences"
            )
            if not start_time_defined:
                start_time = time.time()
                start_time_defined = True
            if batch_data and index:
                indexes = list(range(0, experience_count, self.rl_config.n_samples_per_prompt))
                prompts_data = batch_data['prompts'][indexes]
                prompt_length_data = batch_data['prompt_length'][indexes]
                # preprocess, remove padding
                prompts = truncate_rows(prompts_data, prompt_length_data)
                prompts_list = [prompt.numpy().tolist() for prompt in prompts]

                gc.collect()
                torch.cuda.empty_cache()

                with replace_torch_compile():
                    responses_pad_right = self.actor_hybrid.generate_sequences(copy.deepcopy(prompts_list), extra_info=batch_data)
                responses = remove_padding_and_split_to_list(responses_pad_right, self.tokenizer.eod, pad_token_id)

                responses_length = [torch.tensor([len(response)]) for response in responses]

                if is_multimodal():
                    prompts_data = batch_data['input_ids'][indexes].cpu().unbind()
                else:
                    prompts_data = prompts

                prompts = []
                for prompt in prompts_data:
                    for _ in range(self.rl_config.n_samples_per_prompt):
                        prompts.append(copy.deepcopy(prompt))

                input_ids_list = []
                for prompt, response in zip(prompts, responses):
                    input_ids_list.append(torch.cat((prompt, response), dim=0))

                outputs = {
                    'responses': responses,
                    'input_ids': input_ids_list,
                    'response_length': responses_length
                }
                if is_multimodal():
                    outputs['prompt_length'] = batch_data['input_ids_length']
                self.collect_transfer_dock_data(outputs, index, use_vllm=True, stage_tag="generate_sequences")
                end_time = time.time()

                MsProbe.save_data({"responses": responses, "prompts": prompts})

                ray.get(
                        self.td.update_metrics.remote(
                            "timing/rollout",
                            value=[round(end_time, 4), round(start_time, 4)],
                            cumulate=True
                        )
                )
        profiler_step(actor_generate_profiler)
        MsProbe.debugger_stop('actor_generate_sequences')

        start_sharding_exit_infer = time.time()
        self.sharding_manager.exit_infer_mode()
        sharding_infer_interval += (time.time() - start_sharding_exit_infer)
        ray.get(
            self.td.update_metrics.remote(
                "timing/resharding_to_infer",
                value=[sharding_infer_interval],
                cumulate=True
            )
        )

    @mstx_timer_decorator
    def compute_log_prob(self):
        self.sharding_manager.enter_forward_mode()

        experience_consumer_stage = 'actor_log_prob'
        experience_columns = ['input_ids', 'responses', 'response_length', 'prompt_length']
        if is_multimodal():
            experience_columns.extend(['attention_mask', 'position_ids', 'input_ids_length'])
        experience_count = self.rl_config.actor_logprob_dispatch_size
        sorted_indexes = self.get_dp_range_indexes(experience_count,
                                                   use_vllm=False) if self.rl_config.guarantee_order else None

        actor_compute_log_prob_profiler = profiler_start(self.profiler_config, role="actor_compute_log_prob",
                                                         profiler_iteration=self.prof_iteration)
        MsProbe.debugger_start(self.model[0], tag='actor_compute_log_prob')
        start_time_defined = False
        while self.all_consumed(experience_consumer_stage, sorted_indexes) > 0:
            batch_data, index = self.dispatch_transfer_dock_data(experience_consumer_stage,
                                                                 experience_columns,
                                                                 experience_count,
                                                                 tp_size=self.megatron_config.tensor_model_parallel_size,
                                                                 cp_size=self.megatron_config.context_parallel_size,
                                                                 cp_algo=self.megatron_config.context_parallel_algo,
                                                                 indexes=sorted_indexes.pop(
                                                                     0) if self.rl_config.guarantee_order else None,
                                                                 get_n_samples=False,
                                                                 stage_tag="compute_log_prob")
            if not start_time_defined:
                start_time = time.time()
                start_time_defined = True
            if batch_data and index:
                output, batch = self.actor_hybrid.compute_log_prob(batch_data)
                if self.parallel_state.is_pipeline_last_stage(ignore_virtual=True):
                    # only on last rank. It should be on every tp rank
                    log_probs = torch.cat(output, dim=0)  # (bs, seq_size)
                    log_probs = log_probs.to(torch.float32)
                    log_probs = truncate_rows(log_probs, batch['response_length'])
                    output = {'old_log_prob': log_probs}
                    self.collect_transfer_dock_data(output, index, stage_tag="compute_log_prob")
                end_time = time.time()
                ray.get(
                        self.td.update_metrics.remote(
                            "timing/old_log_p",
                            value=[round(end_time, 4), round(start_time, 4)],
                            cumulate=True
                        )
                )
                ray.get(
                        self.td.update_metrics.remote(
                            "end_time/old_log_p",
                            value=[round(end_time, 4)],
                            cumulate=True
                        )
                )

        profiler_step(actor_compute_log_prob_profiler)
        MsProbe.debugger_stop('actor_compute_log_prob')

    def _build_model_optimizer(self):
        actor_module, optimizer, opt_param_scheduler = self.setup_model_and_optimizer(
            self.model_provider, self.model_type.encoder_or_decoder)

        self.iteration = self.get_iteration()

        return actor_module, optimizer, opt_param_scheduler

    def _build_rollout(self):
        self.actor_model_config = AutoConfig.from_pretrained(
            self.megatron_config.tokenizer_name_or_path, trust_remote_code=self.generate_config.trust_remote_code)

        sampling_config = {"num_completions": self.rl_config.n_samples_per_prompt,
                           **self.generate_config.sampling_config}

        rollout = VLLMInferEngine(
            tokenizer_name_or_path=self.megatron_config.tokenizer_name_or_path,
            train_tensor_parallel_size=self.megatron_config.tensor_model_parallel_size,
            train_pipeline_parallel_size=self.megatron_config.pipeline_model_parallel_size,
            train_expert_parallel_size=self.megatron_config.expert_model_parallel_size,
            train_context_parallel_size=self.megatron_config.context_parallel_size,
            infer_tensor_parallel_size=self.generate_config.infer_tensor_parallel_size,
            infer_pipeline_parallel_size=self.generate_config.infer_pipeline_parallel_size,
            infer_expert_parallel_size=self.generate_config.infer_expert_parallel_size,
            megatron_config=self.megatron_config,
            sampling_config=sampling_config,
            enable_prefix_caching=self.generate_config.enable_prefix_caching,
            num_scheduler_steps=self.generate_config.num_scheduler_steps,
            max_num_seqs=self.generate_config.max_num_seqs,
            max_model_len=self.generate_config.max_model_len,
            dtype=self.generate_config.dtype,
            gpu_memory_utilization=self.generate_config.gpu_memory_utilization,
            trust_remote_code=self.generate_config.trust_remote_code,
            enforce_eager=self.generate_config.enforce_eager,
            torchair_graph=self.generate_config.torchair_graph,
            enable_expert_parallel=self.generate_config.enable_expert_parallel,
            max_num_batched_tokens=self.generate_config.max_num_batched_tokens,
        )
        return rollout

    def _build_sharding_manager(self):
        # perform weight resharding between actor and rollout
        sharding_manager = MegatronShardingManager(
            megatron_model=self.model,
            model_config=self.actor_model_config,
            infer_tensor_parallel_size=self.generate_config.infer_tensor_parallel_size,
            infer_pipeline_parallel_size=self.generate_config.infer_pipeline_parallel_size,
            infer_expert_parallel_size=self.generate_config.infer_expert_parallel_size,
            num_layer_list=self.megatron_config.num_layer_list,
            moe_tp_extend_ep=self.megatron_config.moe_tp_extend_ep,
            parallel_state=self.parallel_state,
            inference_engine=self.inference_model,
            optimizer=self.optimizer,
            optimizer_offload=self.generate_config.offload_train_optimizer,
            grad_offload=self.generate_config.offload_train_grad,
            train_param_offload=self.generate_config.offload_train_param,
            enable_validate=self.rl_config.enable_sharding_validate,
            megatron_offloader=self.actor_offloader,
            noop_layers=self.megatron_config.noop_layers
        )
        return sharding_manager

    def _set_no_sync_func(self):
        config = get_attr_wrapped_model(self.model[0], 'config', allow_none=False)

        config.grad_scale_func = self.optimizer.scale_loss

        if isinstance(self.model[0], self.distributed_data_parallel) and self.megatron_config.overlap_grad_reduce:
            if config.no_sync_func is not None:
                raise ValueError('When overlap_grad_reduce is True, config.no_sync_func must be None; '
                    'a custom no_sync_func is not supported when overlapping grad-reduce')
            config.no_sync_func = [model_chunk.no_sync for model_chunk in self.model]
            if len(self.model) == 1:
                config.no_sync_func = config.no_sync_func[0]

        config.finalize_model_grads_func = self.finalize_model_grads


@ray.remote(resources={"NPU": 0.7})
class ActorHybridWorker(ActorHybridWorkerBase):
    pass