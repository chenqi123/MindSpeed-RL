# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.

import time
import dataclasses
from typing import Callable

import ray
from torch import nn
import torch

from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.utils.optimizer_module import OptimizerConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.config_cls.generate_config import GenerateConfig
from mindspeed_rl.models.actor import Actor
from mindspeed_rl.utils.tokenizer import BaseTokenizer
from mindspeed_rl.workers.base_worker import BaseWorker
from mindspeed_rl.utils.utils import num_floating_point_operations
from mindspeed_rl.utils.pad_process import truncate_rows


@ray.remote(resources={"NPU": 0.7})
class ActorWorker(BaseWorker):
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
            **kwargs
        )

        self.num_floating_point_operations_so_far = 0
        self.actor = None

    def initialize(self):
        self.setup_distributed_rank()
        self.model, self.optimizer, self.opt_param_scheduler = self._build_model_optimizer()

        self.actor = Actor(
            self.model,
            optimizer=self.optimizer,
            opt_param_scheduler=self.opt_param_scheduler,
            beta=self.rl_config.beta,
            mini_batch_size_per_dp=self.rl_config.mini_batch_size
                                   // self.parallel_state.get_data_parallel_world_size(),
            epochs=self.rl_config.epochs,
            shuffle_mini_batch=self.rl_config.shuffle_mini_batch,
            stage=self.megatron_config.stage,
            forward_backward_func=self.forward_backward_func,
            clip_ratio=self.rl_config.clip_ratio,
            micro_batch_size=self.megatron_config.micro_batch_size
        )
        self.empty_cache()

    def init_transfer_dock(self, td):
        self.td = td
        self.empty_cache()

    def get_iteration(self):
        return self.megatron_config.iteration

    def get_consumed_train_samples(self):
        return self.args.consumed_train_samples

    def update(self, kl_ctrl=None):
        start_time = time.time()
        experience_consumer_stage = 'actor_train'
        experience_colums = ['responses', 'advantages', 'old_log_prob',
                             'ref_log_prob', 'input_ids', 'response_length', 'prompt_length']
        experience_count = self.megatron_config.global_batch_size // self.rl_config.n_samples_per_prompt // self.parallel_state.get_data_parallel_world_size()

        #get lr
        learning_rate = None
        for param_group in self.optimizer.param_groups:
            learning_rate = param_group['lr']
        ray.get(self.td.update_metrics.remote(key='grpo/lr', value=learning_rate)) 

        while self.all_consumed(experience_consumer_stage) > 0:
            batch_data, index = self.dispatch_transfer_dock_data(experience_consumer_stage, experience_colums,
                                                                  experience_count, self.rl_config.n_samples_per_prompt,
                                                                  self.megatron_config.tensor_model_parallel_size)
            if batch_data and index:
                metrics = self.actor.update_actor(batch_data, kl_ctrl)
                self.empty_cache()
                self.args.consumed_train_samples += self.megatron_config.global_batch_size // self.rl_config.n_samples_per_prompt
                self.num_floating_point_operations_so_far += num_floating_point_operations(self.args,
                                                                                           self.megatron_config.global_batch_size)
                if self.parallel_state.is_pipeline_last_stage() and self.parallel_state.get_tensor_model_parallel_rank() == 0:
                    ray.get(self.td.update_metrics.remote(value=metrics))
                    ray.get(
                        self.td.update_metrics.remote(
                            "timing/update", 
                            value=[round(time.time(), 4), round(start_time, 4)], 
                            cumulate=True
                        )
                    )

    def save_ckpt(self, iteration: int):
        self.save_checkpoint(iteration, self.model, self.optimizer, self.opt_param_scheduler,
                              self.num_floating_point_operations_so_far)

    def compute_log_prob(self):
        experience_consumer_stage = 'actor_log_prob'
        experience_colums = ['input_ids', 'responses', 'response_length', 'prompt_length']
        experience_count = self.rl_config.experience_count_actor // self.parallel_state.get_data_parallel_world_size()

        while self.all_consumed(experience_consumer_stage) > 0:
            batch_data, index = self.dispatch_transfer_dock_data(experience_consumer_stage, experience_colums,
                                                                  experience_count, self.rl_config.n_samples_per_prompt,
                                                                  tp_size=self.megatron_config.tensor_model_parallel_size)
            if batch_data and index:
                output, batch = self.actor.compute_log_prob(batch_data)
                if self.parallel_state.is_pipeline_last_stage(ignore_virtual=True):
                    # only on last rank. It should be on every tp rank
                    log_probs = torch.cat(output, dim=0)  # (bs, seq_size)
                    log_probs = log_probs.to(torch.float32)
                    log_probs = truncate_rows(log_probs, batch['response_length'])
                    output = {'old_log_prob': log_probs}
                    self.collect_transfer_dock_data(output, index, self.rl_config.n_samples_per_prompt)

        self.empty_cache()

    def _get_megatron_optimizer(
            self,
            model,
            no_wd_decay_cond=None,
            scale_lr_cond=None,
            lr_mult=1.0
    ):
        args = self.args
        kwargs = {}
        for f in dataclasses.fields(OptimizerConfig):
            if hasattr(args, f.name):
                kwargs[f.name] = getattr(args, f.name)
        config = OptimizerConfig(**kwargs)

        optimizer = self.get_megatron_optimizer(config, model, no_wd_decay_cond,
                                                scale_lr_cond, lr_mult)
        opt_param_scheduler = self.get_optimizer_param_scheduler(optimizer)
        return optimizer, opt_param_scheduler

    def _build_model_optimizer(self):
        actor_module = self.get_model(self.model_provider, None)
        if isinstance(actor_module, nn.ModuleList):
            actor_module = [actor_module[0]]
        optimizer, opt_param_scheduler = self._get_megatron_optimizer(model=actor_module)

        # load checkpoint
        if self.megatron_config.load is not None or self.megatron_config.pretrained_checkpoint is not None:
            self.megatron_config.iteration, self.megatron_config.num_floating_point_operations_so_far = self.load_checkpoint(
                actor_module, optimizer, opt_param_scheduler)
        else:
            self.megatron_config.iteration = 0
            self.megatron_config.num_floating_point_operations_so_far = 0

        return actor_module, optimizer, opt_param_scheduler
