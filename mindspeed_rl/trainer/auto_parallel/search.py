# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
import re
import copy
import json
from pathlib import Path
from abc import ABC, abstractmethod

import numpy as np
from omegaconf import OmegaConf

from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.trainer.auto_parallel.system_config import SystemConfig
from mindspeed_rl.trainer.auto_parallel.launch import TaskType, Launch
from mindspeed_rl.trainer.auto_parallel.yaml_config import YamlConfig
from mindspeed_rl.trainer.auto_parallel.search_space import (
    GenerationSearchSpace, ActorSearchSpace, RefSearchSpace
)
from mindspeed_rl.trainer.auto_parallel.cost_model import (
    Sheet, GenerateCostModel, ActorCostModel, ReferenceCostModel, CostModel
)


logger = Loggers("search")


class BaseSearch(ABC):
    def __init__(self, config):
        self.config = config
        self.search_results = {}
        self.max_available_memory = 60.0 * SystemConfig.unit_gb # Bytes
        self.world_size = SystemConfig.rl_config.actor_resource.num_npus
        self.generate_available_memory = self.max_available_memory * SystemConfig.generate_config.gpu_memory_utilization

    def build_search_space(self, class_name, world_size, task_type):
        search_space = class_name(self.config, world_size).build_search_space()
        result = []
        for parallel_config in search_space:
            cost_model = CostModel(self.config, parallel_config, task_type, SystemConfig.model_profile_path)
            params, gradient, optimizer = cost_model.compute_static_memory()
            logger.info(f"build_search_space config: {parallel_config}\n"
                        f"params: {params / SystemConfig.unit_gb:.2f}GB\n"
                        f"gradient: {gradient / SystemConfig.unit_gb:.2f}GB\n"
                        f"optimizer: {optimizer / SystemConfig.unit_gb:.2f}GB")
            
            if task_type == TaskType.GENERATION and params < self.generate_available_memory:
                result.append(parallel_config)
            if task_type == TaskType.REFERENCE and params < self.max_available_memory:
                result.append(parallel_config)
            if task_type == TaskType.UPDATE and (params + gradient + optimizer) < self.max_available_memory:
                result.append(parallel_config)
        
        logger.info(f"The search_space of {task_type.value}: size={len(result)}")
        for config in result:
            logger.info(config)

        return result
    
    def get_optimal_config(self, sheet: Sheet, task_type: TaskType):
        def parse_config_str(config_str):
            parts = config_str.split('_')
            result = {}

            for part in parts:
                match = re.match(r'^([a-zA-Z]+)(\d+)$', part)
                if not match:
                    match = re.match(r'^([a-zA-Z]+[A-Z][a-zA-Z]*)(\d+)$', part)
                
                if match:
                    key = match.group(1)
                    value = int(match.group(2))
                    result[key] = value
            return result

        optimal = sheet.get_minimum_e2etime_row()
        optimal_config_str = optimal['config']
        optimal_config_dict = parse_config_str(optimal_config_str)

        if task_type == TaskType.GENERATION:
            result = {
                'pipeline_model_parallel_size': optimal_config_dict['pp'],
                'tensor_model_parallel_size': optimal_config_dict['tp'],
                'rl_config/actor_rollout_dispatch_size': optimal_config_dict['mbs']
            }
        else:
            result = {
                "pipeline_model_parallel_size": optimal_config_dict['pp'],
                'tensor_model_parallel_size': optimal_config_dict['tp'],
                'virtual_pipeline_model_parallel_size': optimal_config_dict['vpp'],
                'context_parallel_size': optimal_config_dict['cp']
            }

            if task_type == TaskType.REFERENCE:
                result['rl_config/ref_forward_micro_batch_size'] = optimal_config_dict['mbs']
            if task_type == TaskType.UPDATE:
                result['megatron_training/micro_batch_size'] = optimal_config_dict['mbs']

        return result

    def collect_transfer_docker(self, use_cache=True):
        if use_cache and Path(SystemConfig.model_profile_path).exists():
            return

        temp_config = copy.deepcopy(self.config)
        temp_config.megatron_training.train_iters = 1

        auto_parallel_config = OmegaConf.to_container(temp_config.rl_config.auto_parallel, resolve=True)
        auto_parallel_config['launching_task_name'] = TaskType.GENERATION.value
        auto_parallel_config['enabled'] = False
        auto_parallel_config['transfer_dock_path'] = SystemConfig.transfer_dock_path
        auto_parallel_config['serialize_transfer_dock'] = True
        auto_parallel_config['grpo_profile_path'] = SystemConfig.model_profile_path

        temp_config.rl_config.auto_parallel = OmegaConf.create(auto_parallel_config)
        Launch.launch(temp_config, TaskType.GENERATION)

    def is_available(self, infer_config, train_config):
        if infer_config.tensor_model_parallel_size > train_config.tensor_model_parallel_size:
            if train_config.data_parallel_size * train_config.tensor_model_parallel_size < infer_config.tensor_model_parallel_size \
                or train_config.data_parallel_size * train_config.tensor_model_parallel_size % infer_config.tensor_model_parallel_size != 0:
                return False
            return True
        else:
            if train_config.tensor_model_parallel_size % infer_config.tensor_model_parallel_size != 0:
                return False
            return True

    def search_on_slave(self):
        while True:
            task_type = Launch.broadcast()
            if task_type == TaskType.EXIT.value:
                break
            Launch.launch_on_slave()

    @abstractmethod
    def search(self):
        raise NotImplemented("Subclasses must implement this method")


class IntegratedSearch(BaseSearch):
    """全共卡模式下的并行配置搜索"""

    def __init__(self, config):
        super().__init__(config)
        self.optimal_configs = dict()

    def find_avail_generate_config(self, generate_search_space, config):
        enabled_generate_config = None
        for tmp_config in generate_search_space:
            if self.is_available(tmp_config, config):
                enabled_generate_config = tmp_config
                break
        return enabled_generate_config
    
    def search_generate(self, train_search_space, target_search_space):
        logger.info("Start search generate_config:")
        model_result: Sheet = Sheet(self.config, TaskType.GENERATION.value)
        for config in target_search_space:
            logger.info(config)
            # find enabled train_config
            enabled_actor_config = None
            for act_config in train_search_space:
                if self.is_available(config, act_config):
                    enabled_actor_config = act_config
                    break
            
            if not enabled_actor_config:
                model_result.update(config, np.inf, np.inf)
                continue

            if not Path(SystemConfig.generate_profile_path_fmt.format(config)).exists():
                yaml_config = YamlConfig(self.config)
                yaml_config.update_generate_config(config, TaskType.GENERATION)
                yaml_config.update_ref_config(enabled_actor_config.slice_mbs(), TaskType.GENERATION)
                yaml_config.update_actor_config(enabled_actor_config.slice_mbs(), TaskType.GENERATION)
                Launch.launch(yaml_config.get_yaml_config(), TaskType.GENERATION)

            cost_model = GenerateCostModel(self.config, config, TaskType.GENERATION, SystemConfig.model_profile_path)
            model_result.update(
                config, 
                cost_model.get_memory(), 
                cost_model.get_time([SystemConfig.generate_profile_path_fmt.format(config)])
            )
        return self.get_optimal_config(model_result, TaskType.GENERATION)


    def search_ref(self, generate_search_space, target_search_space):
        logger.info("Start search reference_config:")
        sliced_search_space = set([config.slice_dims(self.world_size, True) for config in target_search_space])
        logger.info(f"sliced_search_space of Reference: len={len(sliced_search_space)}")
        for config in sliced_search_space:
            logger.info(config)
            enabled_generate_config = self.find_avail_generate_config(generate_search_space, config)
            if not enabled_generate_config:
                continue

            yaml_config = YamlConfig(self.config)
            yaml_config.update_generate_config(enabled_generate_config, TaskType.REFERENCE)
            yaml_config.update_ref_config(config, TaskType.REFERENCE)
            yaml_config.update_actor_config(config, TaskType.REFERENCE)

            if not Path(yaml_config.get_yaml_config().rl_config.auto_parallel.ref_profile_path).exists():
                Launch.launch(yaml_config.get_yaml_config(), TaskType.REFERENCE)

        ref_model_result: Sheet = Sheet(self.config, 'Reference')
        # 对搜索空间中的配置进行峰值内存建模
        for config in target_search_space:
            sliced_config = config.slice_dims(self.world_size, with_mbs=True)
            if not Path(SystemConfig.ref_profile_path_fmt.format(sliced_config)).exists():
                ref_model_result.update(config, np.inf, np.inf)
                continue

            cost_model = ReferenceCostModel(self.config, config, SystemConfig.model_profile_path)
            if cost_model.get_memory() > self.max_available_memory:
                ref_model_result.update(config, np.inf, np.inf)
                continue

            sliced_config = config.slice_dims(self.world_size)
            if not Path(SystemConfig.ref_profile_path_fmt.format(sliced_config)).exists():
                enabled_generate_config = self.find_avail_generate_config(generate_search_space, config)
                if not enabled_generate_config:
                    ref_model_result.update(config, cost_model.get_memory(), np.inf)
                    continue

                yaml_config = YamlConfig(self.config)
                yaml_config.update_generate_config(enabled_generate_config, TaskType.REFERENCE)
                yaml_config.update_ref_config(sliced_config, TaskType.REFERENCE)
                yaml_config.update_actor_config(sliced_config.slice_mbs(), TaskType.REFERENCE)
                Launch.launch(yaml_config.get_yaml_config(), TaskType.REFERENCE)

            ref_model_result.update(
                config, 
                cost_model.get_memory() / SystemConfig.unit_gb, 
                cost_model.get_time([SystemConfig.ref_profile_path_fmt.format(sliced_config)])
            )
        return self.get_optimal_config(ref_model_result, TaskType.REFERENCE)
    
    def search_update(self, generate_search_space, target_search_space):
        logger.info("Start search actor_update_config:")
        model_result: Sheet = Sheet(self.config, TaskType.UPDATE.value)
        for config in target_search_space:
            logger.info(config)
            # 获取建模数据
            sliced_config = config.slice_dims(self.world_size, with_mbs=True)
            if not Path(SystemConfig.actor_profile_path_fmt.format(sliced_config)).exists():
                generate_config = self.find_avail_generate_config(generate_search_space, sliced_config)
                if generate_config:
                    yaml_config = YamlConfig(self.config)
                    yaml_config.update_generate_config(generate_config, TaskType.UPDATE)
                    yaml_config.update_ref_config(sliced_config, TaskType.UPDATE)
                    yaml_config.update_actor_config(sliced_config, TaskType.UPDATE)
                    Launch.launch(yaml_config.get_yaml_config(), TaskType.UPDATE)
            
            # 内存建模
            cost_model = ActorCostModel(self.config, config, SystemConfig.model_profile_path)
            if cost_model.get_memory() > (self.max_available_memory * 1.2):
                model_result.update(config, np.inf, np.inf)
                continue

            # 性能建模
            sliced_config = config.slice_dims(self.world_size)
            if not Path(SystemConfig.actor_profile_path_fmt.format(sliced_config)).exists():
                generate_config = self.find_avail_generate_config(generate_search_space, sliced_config)
                if generate_config:
                    yaml_config = YamlConfig(self.config)
                    yaml_config.update_generate_config(generate_config, TaskType.UPDATE)
                    yaml_config.update_ref_config(sliced_config, TaskType.UPDATE)
                    yaml_config.update_actor_config(sliced_config, TaskType.UPDATE)
                    Launch.launch(yaml_config.get_yaml_config(), TaskType.UPDATE)

            model_result.update(
                config,
                cost_model.get_memory() / SystemConfig.unit_gb,
                cost_model.get_time([SystemConfig.actor_profile_path_fmt.format(sliced_config)])
            )
        return self.get_optimal_config(model_result, TaskType.UPDATE)

    def search(self):
        if SystemConfig.node_rank != 0:
            self.search_on_slave()
            return

        self.collect_transfer_docker()

        # 构建多任务搜索空间
        generate_search_space = self.build_search_space(GenerationSearchSpace, self.world_size, TaskType.GENERATION)
        ref_search_space = self.build_search_space(RefSearchSpace, self.world_size, TaskType.REFERENCE)
        actor_search_space = self.build_search_space(ActorSearchSpace, self.world_size, TaskType.UPDATE)
        # genearte
        generate_optimal_config = self.search_generate(actor_search_space, generate_search_space)
        self.search_results['optimal_generate_config'] = generate_optimal_config
        # reference_fwd
        ref_optimal_config = self.search_ref(generate_search_space, ref_search_space)
        self.search_results['optimal_ref_config'] = ref_optimal_config
        # actor_update
        actor_optimal_config = self.search_update(generate_search_space, actor_search_space)
        self.search_results['optimal_actor_config'] = actor_optimal_config
        
        logger.info(f"search_result: \n{json.dumps(self.search_results, indent=4)}")


def get_search_method(rl_config, source_config) -> BaseSearch:
    if rl_config.auto_parallel.mode == 'integrated':
        return IntegratedSearch(source_config)
    raise ValueError(f"auto_parallel can not support {rl_config.auto_parallel.mode}")