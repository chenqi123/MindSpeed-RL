# Copyright (c) 2024, HUAWEI CORPORATION.  All rights reserved.
import dataclasses
import copy

import ray
from torch import nn
import torch

from transformers import AutoTokenizer, AutoConfig

from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.config_cls.vllm_config import vLLMConfig
from mindspeed_rl.models.actor_rollout_hybrid import ActorRolloutHybrid
from mindspeed_rl.models.rollout.vllm_engine import VLLMInferEngine, SamplingConfig
from mindspeed_rl.workers.base_worker import BaseWorker
from mindspeed_rl.workers.resharding.megatron_hybrid_model import MegatronHybridModel
from mindspeed_rl.workers.resharding.megatron_sharding_manager import MegatronShardingManager
from mindspeed_rl.utils.utils import remove_padding_and_split_to_list

from megatron.core import parallel_state as mpu
from megatron.core.distributed import finalize_model_grads
from megatron.core.utils import get_model_config
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
from megatron.training.training import get_optimizer_param_scheduler, num_floating_point_operations


@ray.remote(resources={"NPU": 0.7})
class ActorHybridWorker(BaseWorker):
    def __init__(
            self,
            megatron_config: MegatronConfig,
            rl_config: RLConfig,
            generate_config: vLLMConfig,
            model_provider=None,
            **kwargs
    ):
        super().__init__(
            megatron_config,
            rl_config,
            generate_config,
            model_provider=model_provider,
            **kwargs
        )

        self.num_floating_point_operations_so_far = 0
        self.actor_hybrid = None

    def initialize(self):
        self.setup_distributed_rank()
        self.model, self.hybrid_engine, self.optimizer, self.opt_param_scheduler = self._build_model_optimizer()

        config = get_model_config(self.model[0])
        config.finalize_model_grads_func = finalize_model_grads

        self.inference_model = self._build_rollout()
        self.sharding_manager = self._build_sharding_manager()

        self.actor_hybrid = ActorRolloutHybrid(
            self.model,
            optimizer=self.optimizer,
            opt_param_scheduler=self.opt_param_scheduler,
            inference_model=self.inference_model,
            sharding_manager=self.sharding_manager,
            beta=self.rl_config.beta,
            mini_batch_size=self.rl_config.mini_batch_size,
            epochs=self.rl_config.epochs,
            shuffle_minibatch=self.rl_config.shuffle_minibatch,
            generate_config=self.generate_config,
            stage=self.rl_config.stage,
            forward_backward_func=self.forward_backward_func,
            clip_ratio=self.rl_config.clip_ratio,
        )
        self.empty_cache()

    def init_replay_buffer(self, rb):
        self.rb = rb
        self.empty_cache()

    def get_iteration(self):
        return self.args.iteration

    def get_consumed_train_samples(self):
        return self.args.consumed_train_samples

    def update(self, kl_ctrl=None):
        experience_consumer_stage = 'actor_train'
        experience_colums = ['responses', 'advantages', 'old_log_prob',
                             'ref_log_prob', 'input_ids', 'response_length', 'prompt_length']
        experience_count = int(self.megatron_config.global_batch_size / mpu.get_data_parallel_world_size())

        while not ray.get(self.rb.all_consumed.remote(experience_consumer_stage)):
            data_loader, index = self.dispatch_replay_buffer_data(experience_consumer_stage, experience_colums,
                    experience_count, self.rl_config.n_samples_per_prompt, self.args.tensor_model_parallel_size)
            if data_loader and index:
                metrics = self.actor_hybrid.update_actor(data_loader, kl_ctrl)
                self.empty_cache()
                self.args.consumed_train_samples += self.args.global_batch_size
                self.num_floating_point_operations_so_far += num_floating_point_operations(self.args,
                                                                                           self.args.global_batch_size)
                if mpu.is_pipeline_last_stage() and mpu.get_tensor_model_parallel_rank() == 0:
                    return metrics

    def save_checkpoint(self, iteration: int):
        save_checkpoint(iteration, self.model, self.optimizer, self.opt_param_scheduler,
                        self.num_floating_point_operations_so_far)

    def generate_sequences(self):
        experience_consumer_stage = 'actor_rollout'
        experience_colums = ['prompts', 'prompt_length']
        experience_count = self.megatron_config.micro_batch_size

        self.sharding_manager.reshard_to_infer_mode()
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id else self.tokenizer.eos_token_id

        while not ray.get(self.rb.all_consumed.remote(experience_consumer_stage)):
            data_loader, index = self.dispatch_replay_buffer_data(experience_consumer_stage, experience_colums,
                                    experience_count, tp_size=self.args.tensor_model_parallel_size, use_vllm=True)
            if data_loader and index:
                batch_data = next(iter(data_loader))

                # preprocess, remove padding
                prompts = self.truncate_rows(batch_data['prompts'], batch_data['prompt_length'])
                prompts_list = [prompt.numpy().tolist() for prompt in prompts]

                # inference
                responses_pad_right = self.actor_hybrid.generate_sequences(copy.deepcopy(prompts_list))
                responses = remove_padding_and_split_to_list(responses_pad_right, pad_token_id)

                responses_length = [torch.tensor([len(response)]) for response in responses]
                # copy prompts (from 1 to n_samples_per_prompt)
                prompts_data = prompts
                prompts = []
                for prompt in prompts_data:
                    for _ in range(self.rl_config.n_samples_per_prompt):
                        prompts.append(copy.deepcopy(prompt))

                input_ids_list = []
                for prompt, response in zip(prompts, responses):
                    input_ids_list.append(torch.cat((prompt, response), dim=0))

                outputs = {'responses': responses, 'input_ids': input_ids_list,
                           'response_length': responses_length}
                self.collect_replay_buffer_data(outputs, index, self.rl_config.n_samples_per_prompt, use_vllm=True)
        self.sharding_manager.reshard_to_train_mode()
        self.empty_cache()

    def compute_log_prob(self):
        experience_consumer_stage = 'actor_log_prob'
        experience_colums = ['input_ids', 'responses', 'response_length', 'prompt_length']
        experience_count = self.megatron_config.micro_batch_size

        while not ray.get(self.rb.all_consumed.remote(experience_consumer_stage)):
            data_loader, index = self.dispatch_replay_buffer_data(experience_consumer_stage, experience_colums,
                experience_count, self.rl_config.n_samples_per_prompt, tp_size=self.args.tensor_model_parallel_size)
            if data_loader and index:
                output, batch = self.actor_hybrid.compute_log_prob(data_loader)
                if mpu.is_pipeline_last_stage(ignore_virtual=True):
                    # only on last rank. It should be on every tp rank
                    log_probs = torch.cat(output, dim=0)  # (bs, seq_size)
                    log_probs = log_probs.to(torch.float32)
                    log_probs = self.truncate_rows(log_probs, batch['response_length'])
                    output = {'old_log_prob': log_probs}
                    self.collect_replay_buffer_data(output, index, self.rl_config.n_samples_per_prompt)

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
        config.timers = self.timers

        optimizer = get_megatron_optimizer(config, model, no_wd_decay_cond,
                                           scale_lr_cond, lr_mult)
        opt_param_scheduler = get_optimizer_param_scheduler(optimizer)
        return optimizer, opt_param_scheduler

    def _build_model_optimizer(self):
        layer_name_mapping = {
            "qkv_layer_name": "qkv",
            "gate_proj_layer_name": "linear_fc1.weight"
        }
        hybrid_engine = MegatronHybridModel(self.model_provider,
                                            infer_tensor_parallel_size=self.generate_config.infer_tensor_parallel_size,
                                            infer_pipeline_parallel_size=self.generate_config.infer_pipeline_parallel_size,
                                            infer_expert_parallel_size=self.generate_config.infer_expert_parallel_size,
                                            layer_name_mapping=layer_name_mapping,
                                            num_layers=self.args.num_layers,
                                            num_attention_heads=self.args.num_attention_heads,
                                            group_query_attention=self.args.group_query_attention,
                                            num_query_groups=self.args.num_query_groups,
                                            use_distributed_optimizer=self.args.use_distributed_optimizer,
                                            tp_split_expert=self.rl_config.tp_split_expert)
        actor_module = hybrid_engine.this_rank_models
        if isinstance(actor_module, nn.ModuleList):
            actor_module = [actor_module[0]]
        optimizer, opt_param_scheduler = self._get_megatron_optimizer(
            model=actor_module)

        # load checkpoint
        if self.args.load is not None or self.args.pretrained_checkpoint is not None:
            self.args.iteration, self.args.num_floating_point_operations_so_far = load_checkpoint(
                actor_module, optimizer, opt_param_scheduler)
        else:
            self.args.iteration = 0
            self.args.num_floating_point_operations_so_far = 0

        return actor_module, hybrid_engine, optimizer, opt_param_scheduler

    def _build_rollout(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.args.tokenizer_name_or_path, trust_remote_code=True)
        self.actor_model_config = AutoConfig.from_pretrained(
            self.args.tokenizer_name_or_path)

        sampling_config = SamplingConfig(**self.generate_config.sampling_config)
        rollout = VLLMInferEngine(
            tokenizer_name_or_path=self.generate_config.tokenizer_name_or_path,
            train_tensor_parallel_size=self.args.tensor_model_parallel_size,
            train_pipeline_parallel_size=self.args.pipeline_model_parallel_size,
            train_expert_parallel_size=self.args.expert_model_parallel_size,
            infer_tensor_parallel_size=self.generate_config.infer_tensor_parallel_size,
            infer_pipeline_parallel_size=self.generate_config.infer_pipeline_parallel_size,
            infer_expert_parallel_size=self.generate_config.infer_expert_parallel_size,
            sampling_config=sampling_config,
            max_num_seqs=self.generate_config.max_num_seqs,
            max_model_len=self.generate_config.max_model_len,
            dtype=self.generate_config.dtype,
            gpu_memory_utilization=self.generate_config.gpu_memory_utilization,
            trust_remote_code=self.generate_config.trust_remote_code
        )

        return rollout

    def _build_sharding_manager(self):
        # perform weight resharding between actor and rollout
        sharding_manager = MegatronShardingManager(
            module=self.hybrid_engine,
            inference_engine=self.inference_model,
            optimizer=self.optimizer,
            offload_optimizer=self.generate_config.offload_train_optimizer,
            offload_grad=self.generate_config.offload_train_grad,
            enable_validate=self.rl_config.enable_sharding_validate
        )
        return sharding_manager
