# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
import logging

import ray
import torch

from megatron.core import mpu
from megatron.training import get_model
from megatron.training.checkpointing import load_checkpoint
from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.models.reward import Reward
from mindspeed_rl.trainer.utils.core_algos import get_last_reward
from mindspeed_rl.utils.utils import remove_padding_and_split_to_list
from mindspeed_rl.workers.base_worker import BaseWorker

logger = logging.getLogger(__name__)


@ray.remote(resources={"NPU": 1})
class RewardWorker(BaseWorker):
    def __init__(self,
                 megatron_config: MegatronConfig,
                 rl_config: RLConfig,
                 generate_config=None,
                 model_provider=None,
                 **kwargs
                 ):
        super().__init__(megatron_config,
                         rl_config,
                         generate_config=generate_config,
                         model_provider=model_provider,
                         **kwargs)
        self.reward = None

    def initialize(self):
        self.model = get_model(self.model_provider, self.model_type, wrap_with_ddp=False)

        if self.args.load is not None or self.args.pretrained_checkpoint is not None:
            self.timers('load-checkpoint', log_level=0).start(barrier=True)
            self.args.iteration, self.args.num_floating_point_operations_so_far = load_checkpoint(
                self.model, None, None, strict=False)
            self.timers('load-checkpoint').stop(barrier=True)
            self.timers.log(['load-checkpoint'])
        else:
            self.args.iteration = 0
            self.args.num_floating_point_operations_so_far = 0

        self.reward = Reward(
            self.model,
            beta=self.rl_config.beta,
            mini_batch_size=self.rl_config.mini_batch_size,
            epochs=self.rl_config.epochs,
            shuffle_minibatch=self.rl_config.shuffle_minibatch,
            stage=self.rl_config.stage,
            forward_backward_func=self.forward_backward_func,
        )

    def init_replay_buffer(self, rb):
        self.rb = rb

    def compute_rm_score(self):
        experience_consumer_stage = 'reward_scores'
        experience_colums = ['input_ids', 'prompts', "responses"]
        experience_count = self.megatron_config.micro_batch_size

        while not ray.get(self.rb.all_consumed.remote(experience_consumer_stage)):
            data_loader, index = self.dispatch_replay_buffer_data(experience_consumer_stage, experience_colums,
                                                                  experience_count)
            if data_loader and index:
                # output = {'reward_scores' : torch.full((experience_count, 3), fill_value=torch.distributed.get_rank())}
                output, batch = self.reward.compute_rm_score(data_loader)
                if mpu.is_pipeline_last_stage():
                    prompts_unpad = remove_padding_and_split_to_list(batch["prompts"], 128009)
                    prompt_lens = [len(prompt) for prompt in prompts_unpad]

                    rm_score = torch.cat(output, dim=0).squeeze(-1)  # (bs, seq_size)
                    rm_score = rm_score.to(torch.float32)
                    rm_score = rm_score[:, prompt_lens:]  ## TODO 算法待整理
                    last_rewards = get_last_reward(
                        batch,
                        rm_score,
                        n_sample_batch=self.rl_config.n_samples_per_prompt
                    )
                    output = {'rm_scores': rm_score, 'token_level_rewards': last_rewards}
                self.collect_replay_buffer_data(output, index)

        self.empty_cache()
