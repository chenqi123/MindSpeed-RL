# Copyright (c) 2024, HUAWEI CORPORATION.  All rights reserved.
import time

import ray
import torch

from megatron.core import mpu
from megatron.training import get_model
from megatron.training.checkpointing import load_checkpoint
from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.models.reference import Reference
from mindspeed_rl.workers.base_worker import BaseWorker

_TRAIN_START_TIME = time.time()


@ray.remote(resources={"NPU": 1})
class ReferenceWorker(BaseWorker):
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
        self.reference = None

    def initialize(self):
        self.model = get_model(self.model_provider, self.model_type, wrap_with_ddp=False)

        if self.args.load is not None or self.args.pretrained_checkpoint is not None:
            self.timers('load-checkpoint', log_level=0).start(barrier=True)
            self.args.iteration, self.args.num_floating_point_operations_so_far = load_checkpoint(
                self.model, None, None)
            self.timers('load-checkpoint').stop(barrier=True)
            self.timers.log(['load-checkpoint'])
        else:
            self.args.iteration = 0
            self.args.num_floating_point_operations_so_far = 0

        self.reference = Reference(
            self.model,
            beta=self.rl_config.beta,
            mini_batch_size=self.rl_config.mini_batch_size,
            epochs=self.rl_config.epochs,
            shuffle_minibatch=self.rl_config.shuffle_minibatch,
            generate_config=self.generate_config,
            stage=self.rl_config.stage,
            forward_backward_func=self.forward_backward_func
        )

    def init_replay_buffer(self, rb):
        self.rb = rb

    def compute_log_prob(self):
        experience_consumer_stage = 'ref_log_prob'
        experience_colums = ['input_ids', 'responses']
        experience_count = self.megatron_config.micro_batch_size

        while not ray.get(self.rb.all_consumed.remote(experience_consumer_stage)):
            data_loader, index = self.dispatch_replay_buffer_data(experience_consumer_stage, experience_colums,
                                                                  experience_count)
            if data_loader and index:
                output = self.reference.compute_log_prob(data_loader)

                if mpu.is_pipeline_last_stage(ignore_virtual=True):
                    # only on last rank. It should be on every tp rank
                    log_probs = torch.cat(output, dim=0)  # (bs, seq_size)
                    log_probs = log_probs.to(torch.float32)
                    output = {'ref_log_prob': log_probs}
                    self.collect_replay_buffer_data(output, index)

        self.empty_cache()
