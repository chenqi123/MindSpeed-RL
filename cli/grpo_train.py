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
Note that we don't combine the main with trainer as trainer is used by other main.
"""
import ray
import hydra
from typing import Dict
from ray.util.placement_group import placement_group

try:
    from mindspeed_rl.utils import megatron_adaptor
except ImportError:
    from mindspeed_rl.utils.loggers import Loggers
    Loggers().logger.warning('megatron_adaptor is failed to import.')

from mindspeed_llm.core import get_megatron_optimizer_wrapper
from mindspeed_llm.core.pipeline_parallel.schedules import get_forward_backward_func_wrapper
from mindspeed_llm.training import get_model_wrapper
from mindspeed_llm.training.checkpointing import load_checkpoint_wrapper, save_checkpoint_wrapper
from mindspeed_llm.training.utils import unwrap_model_wrapper

from megatron.core import parallel_state
from megatron.core.optimizer import get_megatron_optimizer
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
from megatron.training.training import get_optimizer_param_scheduler
from megatron.training import get_args, get_tokenizer
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core import DistributedDataParallel as LocalDDP
from megatron.legacy.model import Float16Module
from megatron.training.training import get_model, unwrap_model
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig

from mindspeed_rl.trainer.utils.initialize import initialize_megatron
from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.config_cls.vllm_config import vLLMConfig
from mindspeed_rl.datasets.prompts_dataset import PromptDataset, build_prompt_data_loader
from mindspeed_rl.datasets.utils import build_train_valid_test_datasets
from mindspeed_rl.models.models import rm_model_provider, gpt_model_provider
from mindspeed_rl.workers.rule_reward import RuleReward
from mindspeed_rl.trainer.grpo_trainer_hybrid import RayGRPOTrainer
from mindspeed_rl.workers.scheduler.launcher import RayActorGroup, get_npu_deployment
from mindspeed_rl.workers.actor_hybrid_worker import ActorHybridWorker
from mindspeed_rl.workers.reference_woker import ReferenceWorker
from mindspeed_rl.workers.reward_woker import RewardWorker


def parse_training_config(config: Dict):
    """
    解析训练配置，提取 actor、ref、reward、rl 和 generate 的配置。

    :param config: 输入的全局配置字典。
    :return: 包含 actor_config、ref_config、reward_config、rl_config 和 generate_config 的实例。
    """
    actor_config = MegatronConfig({**config.get("megatron_training"), **config.get("actor_config")},
                                  config.get('model'))
    ref_config = MegatronConfig({**config.get("megatron_training"), **config.get("ref_config")},
                                config.get('model'))
    reward_config = MegatronConfig({**config.get("megatron_training"), **config.get("reward_config")},
                                   config.get('model'))
    rl_config = RLConfig(config.get("rl_config"))
    generate_config = vLLMConfig(config.get("generate_config"))

    return actor_config, ref_config, reward_config, rl_config, generate_config


def get_colocate_placement_group(rl_config):
    if rl_config.colocate_actor_ref or rl_config.colocate_all_models:
        actor_num_npus = get_npu_deployment(rl_config, ActorHybridWorker)
        ref_num_npus = get_npu_deployment(rl_config, ReferenceWorker)
        assert (
                actor_num_npus == ref_num_npus
        ), f"num_npus must be the same when colocate actor and ref model."

        cpu_nums = 3 if rl_config.colocate_all_models else 2
        bundles = [{"NPU": 1, "CPU": cpu_nums}
                   for _ in range(actor_num_npus)]
        pg = placement_group(bundles, strategy="PACK")
        ray.get(pg.ready())
        return pg
    else:
        return None


@ray.remote
def train(config):
    actor_config, ref_config, reward_config, rl_config, generate_config = parse_training_config(config)

    pg = get_colocate_placement_group(rl_config)
    actor_worker = RayActorGroup(
        worker=ActorHybridWorker,
        pg=pg,
        megatron_config=actor_config,
        rl_config=rl_config,
        generate_config=generate_config,
        model_provider=gpt_model_provider,
        initialize_func=initialize_megatron,
        parallel_state=parallel_state,
        get_model=get_model_wrapper(get_model),
        get_megatron_optimizer=get_megatron_optimizer_wrapper(get_megatron_optimizer),
        get_optimizer_param_scheduler=get_optimizer_param_scheduler,
        load_checkpoint=load_checkpoint_wrapper(load_checkpoint),
        save_checkpoint=save_checkpoint_wrapper(save_checkpoint),
        get_args=get_args,
        get_tokenizer=get_tokenizer,
        get_forward_backward_func=get_forward_backward_func_wrapper(get_forward_backward_func),
        float16_module=Float16Module,
        unwrap_model=unwrap_model_wrapper(unwrap_model),
        local_ddp=LocalDDP,
        distributed_data_parallel_config=DistributedDataParallelConfig,
    ).initialize()

    reference_worker = RayActorGroup(
        worker=ReferenceWorker,
        pg=pg,
        megatron_config=ref_config,
        rl_config=rl_config,
        model_provider=gpt_model_provider,
        initialize_func=initialize_megatron,
        parallel_state=parallel_state,
        get_model=get_model_wrapper(get_model),
        get_megatron_optimizer=get_megatron_optimizer_wrapper(get_megatron_optimizer),
        get_optimizer_param_scheduler=get_optimizer_param_scheduler,
        load_checkpoint=load_checkpoint_wrapper(load_checkpoint),
        save_checkpoint=save_checkpoint_wrapper(save_checkpoint),
        get_args=get_args,
        get_tokenizer=get_tokenizer,
        get_forward_backward_func=get_forward_backward_func_wrapper(get_forward_backward_func),
    ).initialize()

    if not rl_config.colocate_all_models:
        pg = None

    ## TODO 增加reward info字段，循环遍历读出
    reward_list = []

    if rl_config.reward_resource:
        reward_worker = RayActorGroup(
            worker=RewardWorker,
            pg=pg,
            megatron_config=reward_config,
            rl_config=rl_config,
            model_provider=rm_model_provider,
            initialize_func=initialize_megatron,
            parallel_state=parallel_state,
            get_model=get_model_wrapper(get_model),
            get_megatron_optimizer=get_megatron_optimizer_wrapper(get_megatron_optimizer),
            get_optimizer_param_scheduler=get_optimizer_param_scheduler,
            load_checkpoint=load_checkpoint_wrapper(load_checkpoint),
            save_checkpoint=save_checkpoint_wrapper(save_checkpoint),
            get_args=get_args,
            get_tokenizer=get_tokenizer,
            get_forward_backward_func=get_forward_backward_func_wrapper(get_forward_backward_func),
        ).initialize()

        reward_list.append(reward_worker)

    if rl_config.rule_reward:
        rule_reward = RuleReward.remote()
        rule_reward.initialize.remote(reward_config)
        reward_list.append(rule_reward)

    train_ds, _, _ = build_train_valid_test_datasets(
        data_prefix=[actor_config.data_path, ],
        splits_string=actor_config.split,
        seq_length=actor_config.seq_length,
        train_valid_test_num_samples=[
            actor_config.train_iters * actor_config.global_batch_size, 0, 0
        ],
        seed=actor_config.seed,
        dataset_cls=PromptDataset,
        args=actor_config
    )
    actor_worker.wait_all_ref_objs_run_over()
    reference_worker.wait_all_ref_objs_run_over()
    for reward in reward_list:
        if hasattr(reward, 'wait_all_ref_objs_run_over'):
            reward.wait_all_ref_objs_run_over()

    consumed_train_samples = actor_worker.get_consumed_train_samples()
    data_loader = build_prompt_data_loader(actor_config, train_ds, consumed_train_samples)

    trainer = RayGRPOTrainer(
        actor_worker,
        reference_worker,
        reward_list,
        tokenizer_name_or_path=actor_config.tokenizer_name_or_path,
        global_batch_size=actor_config.global_batch_size,
        micro_batch_size=actor_config.micro_batch_size,
        train_iters=actor_config.train_iters,
        save_interval=actor_config.save_interval,
        dataset_additional_keys=actor_config.dataset_additional_keys,
        **rl_config.__dict__
    )

    trainer.fit(data_loader)


@hydra.main(config_path='../configs', config_name='grpo_trainer_qwen25-7b', version_base=None)
def main(config):
    if not ray.is_initialized():
        # this is for local ray cluster
        ray.init(runtime_env={
            'env_vars': {"RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "True",
                         'TOKENIZERS_PARALLELISM': 'true',
                         'NCCL_DEBUG': 'WARN'}})

    ray.get(train.remote(config))


if __name__ == '__main__':
    main()
