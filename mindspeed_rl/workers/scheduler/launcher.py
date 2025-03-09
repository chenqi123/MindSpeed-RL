# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.

from types import ModuleType
from typing import Type, Dict, Callable

import ray
from ray.util.placement_group import PlacementGroup
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.config_cls.vllm_config import vLLMConfig
from mindspeed_rl.workers.base_worker import BaseWorker
from mindspeed_rl.workers.actor_hybrid_worker import ActorHybridWorker
from mindspeed_rl.workers.reference_woker import ReferenceWorker
from mindspeed_rl.workers.reward_woker import RewardWorker


def get_rl_resource_by_worker_type(rl_config: RLConfig, worker: Type[BaseWorker]):
    if (worker.__ray_actor_class__.__name__ ==
            ActorHybridWorker.__ray_actor_class__.__name__):
        return rl_config.actor_resource
    elif (worker.__ray_actor_class__.__name__ ==
          RewardWorker.__ray_actor_class__.__name__):
        return rl_config.reward_resource
    elif (worker.__ray_actor_class__.__name__ ==
          ReferenceWorker.__ray_actor_class__.__name__):
        return rl_config.reference_resource
    else:
        assert False


def get_npu_deployment(rl_config: RLConfig, worker: Type[BaseWorker]):
    return get_rl_resource_by_worker_type(rl_config, worker).num_npus


class RayActorGroup:
    def __init__(
            self,
            worker: Type[BaseWorker],
            pg: PlacementGroup,
            megatron_config: MegatronConfig,
            rl_config: RLConfig,
            model_provider: Callable,
            initialize_func: Callable,
            parallel_state: ModuleType,
            get_model: Callable = None,
            get_megatron_optimizer: Callable = None,
            get_optimizer_param_scheduler: Callable = None,
            load_checkpoint: Callable = None,
            save_checkpoint: Callable = None,
            get_args: Callable = None,
            get_tokenizer: Callable = None,
            get_forward_backward_func: Callable = None,
            generate_config: vLLMConfig = None,
            resources: Dict[str, float] = None,
            num_resources_per_node: int = None,
            **kwargs
    ):
        self.worker = worker
        self.megatron_config = megatron_config
        self.rl_config = rl_config
        self.generate_config = generate_config
        self.model_provider = model_provider
        self.initialize_func = initialize_func
        self.parallel_state = parallel_state
        self.get_model = get_model
        self.get_megatron_optimizer = get_megatron_optimizer
        self.get_optimizer_param_scheduler = get_optimizer_param_scheduler
        self.load_checkpoint = load_checkpoint
        self.save_checkpoint = save_checkpoint
        self.get_args = get_args
        self.get_tokenizer = get_tokenizer
        self.get_forward_backward_func = get_forward_backward_func
        self.kwargs = kwargs
        self.num_npus = get_npu_deployment(rl_config, worker)
        self.resources = resources
        self.num_resources_per_node = num_resources_per_node
        self.actor_handlers = []
        self.temp_actor_ref_objs = []
        self.initialize_actor_handlers(pg)

    def initialize_actor_handlers(self, pg):
        world_size = self.num_npus
        pg = self.get_placement_group(pg=pg)

        master_actor = self.build_master_actor(pg, world_size)
        if world_size > 1:
            self.build_worker_actor(master_actor, pg, world_size)

    def get_placement_group(self, pg: PlacementGroup = None) -> PlacementGroup:
        if pg is not None:
            return pg

        bundles = [{"NPU": 1, "CPU": 1} for _ in range(self.num_npus)]
        pg = ray.util.placement_group(bundles, strategy="PACK")
        ray.get(pg.ready())
        return pg

    def create_actor_handlers(self, pg, world_size, rank_index, master_addr, master_port) \
            -> ray.actor.ActorHandle:
        runtime_env = {
            "env_vars": {
                "MASTER_ADDR": master_addr if master_addr else "localhost",
                "MASTER_PORT": str(master_port) if master_port else "",
                "WORLD_SIZE": str(world_size),
                "RANK": str(rank_index),
            }
        }
        return self.worker.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=rank_index
            ),
            runtime_env=runtime_env
        ).remote(
            self.megatron_config,
            self.rl_config,
            self.generate_config,
            model_provider=self.model_provider,
            initialize_func=self.initialize_func,
            parallel_state=self.parallel_state,
            get_model=self.get_model,
            get_megatron_optimizer=self.get_megatron_optimizer,
            get_optimizer_param_scheduler=self.get_optimizer_param_scheduler,
            load_checkpoint=self.load_checkpoint,
            save_checkpoint=self.save_checkpoint,
            get_args=self.get_args,
            get_tokenizer=self.get_tokenizer,
            get_forward_backward_func=self.get_forward_backward_func,
            **self.kwargs
        )

    def build_master_actor(self, pg, world_size) -> ray.actor.ActorHandle:
        actor_handle = self.create_actor_handlers(
            pg, world_size, 0, None, None)
        self.actor_handlers.append(actor_handle)
        return actor_handle

    def build_worker_actor(self, master_handler, pg, world_size) -> None:
        master_addr, master_port = ray.get(master_handler.get_master_addr_port.remote())
        for rank in range(1, world_size):
            self.actor_handlers.append(self.create_actor_handlers(
                pg, world_size, rank, master_addr, master_port))

    def execute_async_command(self, method_name: str, *args, **kwargs):
        ray_objs = []
        for handler in self.actor_handlers:
            if hasattr(handler, method_name) and callable(getattr(handler, method_name)):
                ray_objs.append(getattr(handler, method_name, None).remote(*args, **kwargs))
        return ray_objs

    def execute_sync_command(self, method_name: str, *args, **kwargs):
        return ray.get(self.execute_async_command(method_name, *args, **kwargs))

    def async_init_replay_buffer(self, rb):
        for actor in self.actor_handlers:
            self.temp_actor_ref_objs.append(actor.init_replay_buffer.remote(rb))

    def sync_init_replay_buffer(self, rb):
        for actor in self.actor_handlers:
            ray.get(actor.init_replay_buffer.remote(rb))

    def wait_all_ref_objs_run_over(self):
        for ref_obj in self.temp_actor_ref_objs:
            ray.get(ref_obj)
        self.temp_actor_ref_objs.clear()

    def get_iteration(self):
        return ray.get(self.actor_handlers[0].get_iteration.remote())

    def generate_sequences(self, blocking=False):
        for actor in self.actor_handlers:
            self.temp_actor_ref_objs.append(actor.generate_sequences.remote())
        if blocking:
            ray.get(self.temp_actor_ref_objs)

    def compute_log_prob(self, blocking=False):
        for actor in self.actor_handlers:
            self.temp_actor_ref_objs.append(actor.compute_log_prob.remote())
        if blocking:
            ray.get(self.temp_actor_ref_objs)

    def compute_rm_score(self, blocking=False):
        for actor in self.actor_handlers:
            self.temp_actor_ref_objs.append(actor.compute_rm_score.remote())
        if blocking:
            ray.get(self.temp_actor_ref_objs)

    def update(self, kl_ctrl):
        actor_train_objs = []
        for actor in self.actor_handlers:
            actor_train_objs.append(actor.update.remote(kl_ctrl))
        return ray.get(actor_train_objs)

    def save_checkpoint(self, iteration):
        actor_train_objs = []
        for actor in self.actor_handlers:
            actor_train_objs.append(actor.save_checkpoint.remote(iteration))
        return ray.get(actor_train_objs)

    def initialize(self):
        for actor in self.actor_handlers:
            self.temp_actor_ref_objs.append(actor.initialize.remote())
        return self

    def get_consumed_train_samples(self):
        return ray.get(self.actor_handlers[0].get_consumed_train_samples.remote())
