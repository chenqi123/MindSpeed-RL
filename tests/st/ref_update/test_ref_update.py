#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd.2023-2025. All rights reserved.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reversed.

import sys
import logging
from datetime import timedelta
from tokenize import group
from unittest import TestCase
from unittest.mock import MagicMock
from venv import logger
import ray
import hydra
import torch
import yaml
from pathlib import Path

from mindspeed_rl.config_cls.validate_config import validate_rl_args
from mindspeed_rl.models.rollout.vllm_engine import VLLMInferEngine

from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.config_cls.mindstudio_config import ProfilerConfig, MsprobeConfig
from mindspeed_rl.config_cls.generate_config import GenerateConfig
from mindspeed_rl.trainer.grpo_trainer_hybrid import RayGRPOTrainer
from mindspeed_rl.workers.scheduler.launcher import RayActorGroup
from mindspeed_rl.workers.actor_hybrid_worker import ActorHybridWorkerBase
from mindspeed_rl.workers.reference_woker import ReferenceWorkerBase
from mindspeed_rl.utils.compute import get_parallel_state

curr_file_dir = Path(__file__).absolute().parent.parent.parent.parent
sys.path.append(curr_file_dir)

from cli.train_grpo import get_megatron_module, gpt_model_provider, initialize_megatron

logger = Loggers("test_ref_updte", logger_level=logging.DEBUG)

CHECK_M = 3


def make_megatron_config(args):

    actor_config = MegatronConfig(
        {
            **args.get("megatron_training"),
            **args.get("actor_config"),
        },
        args.get("model"),
    )

    rl_config = RLConfig(args.get("rl_config"))

    ref_config = MegatronConfig(
        {
            **args.get("megatron_training"),
            **args.get("ref_config"),
        },
        args.get("model"),
    )
    reward_config = MegatronConfig(
        {
            **args.get("megatron_training"),
        },
        args.get("model"),
    )

    generate_config = GenerateConfig(args.get("generate_config"))

    validate_rl_args(actor_config, ref_config, reward_config, rl_config, generate_config)

    profiler_config = {}

    profiler_config.update(
        {
            "common": ProfilerConfig(args.get("profiler_config", {}).get(f"common", {}), role="common"),
        }
    )

    msprobe_config = MsprobeConfig(args.get("msprobe_config", {}), role="common")

    return {
        "actor_config": actor_config,
        "ref_config": ref_config,
        "reward_config": reward_config,
        "rl_config": rl_config,
        "generate_config": generate_config,
        "profiler_config": profiler_config,
        "msprobe_config": msprobe_config,
    }


path_test_tmp = curr_file_dir.joinpath("tmp/test_ref_update")
path_test_tmp.mkdir(exist_ok=True, parents=True)
path_test_tmp_save = path_test_tmp.joinpath("saved_layers")
path_test_tmp_save.mkdir(exist_ok=True, parents=True)
path_test_tmp_save_ref = path_test_tmp_save.joinpath("ref")
path_test_tmp_save_actor = path_test_tmp_save.joinpath("actor")
path_test_tmp_save_ref.mkdir(exist_ok=True, parents=True)
path_test_tmp_save_actor.mkdir(exist_ok=True, parents=True)


def pre_ref_update(self):

    print(f"[pre_ref_update()] rank: {self.rank}, list_dp: {get_parallel_state()._DATA_PARALLEL_GLOBAL_RANKS}")
    self.megatron_offloader.offload_param()
    self.ref_params = dict(self.reference.model[0].named_parameters())

    #! TEST: Modify the first n weights and perform verification.
    count = 0
    for k, v in self.ref_params.items():
        v.add_(-v)
        v.add_(torch.ones_like(v, device=v.device))
        torch.save(v.cpu(), path_test_tmp_save_ref.joinpath(f"pre_rank_{self._local_rank}_" + k + ".pt"))
        count += 1
        if count == CHECK_M:
            break
    return get_parallel_state()._DATA_PARALLEL_GLOBAL_RANKS


def post_ref_update(self):
    from mindspeed_rl.utils.compute import get_parallel_state

    print("post_ref_update")
    self.megatron_offloader.onload_param()

    if len(get_parallel_state()._DATA_PARALLEL_GLOBAL_RANKS) > 1:
        rank_dp0 = get_parallel_state()._DATA_PARALLEL_GLOBAL_RANKS[0]
        print(f"Start DP broadcast sync.")
        for _, v in self.ref_params.items():
            torch.distributed.broadcast(v, src=rank_dp0, group=get_parallel_state()._DATA_PARALLEL_GROUP)
        print(f"Finished DP broadcast sync.")

    else:
        print(f"DP=1, ignore ref dp broadcast.")

    #! TEST: Modify the first n weights and perform verification.
    count = 0
    for k, v in self.ref_params.items():
        torch.save(v.cpu(), path_test_tmp_save_ref.joinpath(f"post_rank_{self._local_rank}_" + k + ".pt"))
        count += 1
        if count == CHECK_M:
            break
    #!


def sync_weight_to_ref(self, peer_handler: ray.actor.ActorHandle):
    import pandas as pd
    import math

    self.empty_cache()

    self.sharding_manager.megatron_offloader.onload_param()

    list_param = list(self.actor_hybrid.train_actor.model[0].named_parameters())

    num_param = len(list_param)
    dict_param_info = [
        {
            "param_name": k,
            "size": math.prod(v.shape) * v.dtype.itemsize // 1024,
            "dype": str(v.dtype),
            "shape": str(list(v.shape)),
        }
        for k, v in list_param
    ]
    df = pd.DataFrame(dict_param_info)

    print(f"Num of weight to sync: {len(df)}")
    print(f"Size of weight to sync: {sum(df['size'])/1024} MB.")

    #! TEST: Modify the first n weights and perform verification.
    count = 0
    for k, v in list_param:
        v.add_(-v)
        torch.save(v.cpu(), path_test_tmp_save_actor.joinpath(f"rank_{self._local_rank}_" + k + ".pt"))
        count += 1
        if count == CHECK_M:
            break

    peer_rank = ray.get(peer_handler.get_value.remote("_local_rank"))
    for i, (key, val) in enumerate(list_param):
        size = math.prod(val.shape) * val.dtype.itemsize / 1024 / 1024
        logger.debug(f"NPU: {self._local_rank} --> {peer_rank}, ({i:-4d} / {num_param:-4d}) {size:.2f} MB, {key}")

        ray.get(peer_handler.receive_from_actor.remote(key, val.cpu()))

    logger.info(f"ActorHybridWorker (rank: {self._local_rank}) sync done")
    self.sharding_manager.megatron_offloader.offload_param()


ReferenceWorkerBase.post_ref_update = post_ref_update
ReferenceWorkerBase.pre_ref_update = pre_ref_update

ActorHybridWorkerBase.sync_weight_to_ref = sync_weight_to_ref


@ray.remote(resources={"NPU": 0.7})
class ReferenceWorker(ReferenceWorkerBase):
    pass


@ray.remote(resources={"NPU": 0.7})
class ActorHybridWorker(ActorHybridWorkerBase):
    pass


class TestRefUpdate:
    """
    Test reference model update with ref-actor spliting mode.
    """

    def __init__(self, args) -> None:
        actor_config, ref_config, _, rl_config, generate_config, profiler_config, msprobe_config = make_megatron_config(args).values()
        tokenizer = MagicMock()

        self.actor_worker = RayActorGroup(
            worker=ActorHybridWorker,
            placement_group=None,
            megatron_config=actor_config,
            rl_config=rl_config,
            generate_config=generate_config,
            model_provider=gpt_model_provider,
            profiler_config=profiler_config["common"],
            msprobe_config=msprobe_config,
            tokenizer=tokenizer,
            initialize_func=initialize_megatron,
            get_megatron_module=get_megatron_module,
            global_batch_size=actor_config.global_batch_size * rl_config.n_samples_per_prompt,
        ).initialize()

        self.reference_worker = RayActorGroup(
            worker=ReferenceWorker,
            placement_group=None,
            megatron_config=ref_config,
            rl_config=rl_config,
            generate_config=generate_config,
            model_provider=gpt_model_provider,
            profiler_config=profiler_config["common"],
            msprobe_config=msprobe_config,
            tokenizer=tokenizer,
            initialize_func=initialize_megatron,
            get_megatron_module=get_megatron_module,
            global_batch_size=actor_config.global_batch_size * rl_config.n_samples_per_prompt,
        ).initialize()

        self.actor_worker.wait_all_ref_objs_run_over()
        self.reference_worker.wait_all_ref_objs_run_over()

        self.trainer = RayGRPOTrainer(
            self.actor_worker,
            self.reference_worker,
            reward_list=[],
            tokenizer=tokenizer,
            global_batch_size=actor_config.global_batch_size,
            micro_batch_size=rl_config.adv_dispatch_size,
            train_iters=actor_config.train_iters,
            save_interval=actor_config.save_interval,
            dataset_additional_keys=actor_config.dataset_additional_keys,
            **rl_config.dict(),
        )

    def reference_update(self):
        self.trainer.update_ref()
        print(f"reference_update done.")


@hydra.main(
    config_path="../configs/",
    config_name="test_grpo_trainer_qwen25_7b_ref_update",
    version_base=None,
)
def main(config):
    if not ray.is_initialized():
        # this is for local ray luster
        logger.info("start initializing local ray cluster")
        rl_config = RLConfig(config.get("rl_config"))
        with open(Path(curr_file_dir).joinpath(rl_config.runtime_env_path)) as file:
            runtime_env = yaml.safe_load(file)
        logger.info(f"ray init with runtime_env: {runtime_env}")
        ray.init(runtime_env=runtime_env)

    test_case = TestRefUpdate(config)
    test_case.reference_update()

    print("Reference sync test done.")


if __name__ == "__main__":
    main()
