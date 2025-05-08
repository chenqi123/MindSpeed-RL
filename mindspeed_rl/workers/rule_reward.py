# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
import copy
from collections import defaultdict

import ray
import torch
from transformers import AutoTokenizer

from mindspeed_rl.models.rule_verifier import compute_verifier_score
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.trainer.utils.transfer_dock import pad_experience
from mindspeed_rl.utils.utils import get_least_common_multiple, get_current_dp_range_indexes

logger = Loggers("rule_reward")


@ray.remote
class RuleReward(object):
    @staticmethod
    def _build_categories_to_config_mapping(rl_config):
        verifier_func = rl_config.verifier_function
        func_mapping = defaultdict(list)
        weight_mapping = defaultdict(list)
        configs_mapping = dict()
        for verifier in verifier_func:
            if 'category' not in verifier:
                return None
            category = str(verifier['category'])
            func_name = verifier['func']
            weight = verifier['weight']
            if verifier['type'] == 'rule':
                func_mapping[category].append(func_name)
                weight_mapping[category].append(weight)
        for k in func_mapping.keys():
            config = copy.deepcopy(rl_config)
            config.verifier_function = func_mapping[k]
            config.verifier_weight = weight_mapping[k]
            configs_mapping[k] = config
        return configs_mapping

    def initialize(self, megatron_config, rl_config, tokenizer):
        self.rl_config = rl_config
        self.megatron_config = megatron_config
        self.n_samples_per_prompt = rl_config.n_samples_per_prompt
        self.tokenizer = tokenizer
        self.hf_tokenizer = AutoTokenizer.from_pretrained(megatron_config.tokenizer_name_or_path,
                                                          trust_remote_code=True)
        self.categories_to_config_mapping = self._build_categories_to_config_mapping(self.rl_config)

    def init_transfer_dock(self, td):
        self.td = td

    def _compute_rm_score_with_categories(self, batch_data, index):
        token_level_rewards_list = []
        batch_category = self.hf_tokenizer.batch_decode(batch_data["category"], skip_special_tokens=True)
        pad_token_id = self.tokenizer.pad if self.tokenizer.pad else self.tokenizer.eod
        for category in self.categories_to_config_mapping.keys():
            use_verifier_mask = torch.tensor([sample_category == category for sample_category in batch_category])
            selected_index = [index[i] for i in range(len(index)) if use_verifier_mask[i]]
            if not selected_index:
                continue
            cat_batch_data = {key: value[use_verifier_mask] for key, value in batch_data.items()}
            catgory_token_level_rewards, catgory_metrics = compute_verifier_score(cat_batch_data,
                                                                                  self.megatron_config,
                                                                                  self.categories_to_config_mapping[
                                                                                      category],
                                                                                  self.hf_tokenizer, pad_token_id)
            token_level_rewards_list.append(catgory_token_level_rewards)
            for key, value in catgory_metrics.items():
                ray.get(self.td.update_metrics.remote(key, value=value, cumulate=True))
        return token_level_rewards_list

    def compute_rm_score(self):
        experience_consumer_stage = 'rule_reward'
        experience_columns = ['prompts', 'responses', 'response_length', *self.megatron_config.dataset_additional_keys]
        experience_count = get_least_common_multiple(self.rl_config.verifier_micro_batch_size,
                                                     self.rl_config.n_samples_per_prompt)
        assign_batch_size = self.megatron_config.global_batch_size * self.rl_config.n_samples_per_prompt
        sorted_indexes = get_current_dp_range_indexes(experience_count=experience_count,
                                                      assign_batch_size=assign_batch_size) if self.rl_config.guarantee_order else None

        pad_token_id = self.tokenizer.pad if self.tokenizer.pad else self.tokenizer.eod
        while not ray.get(self.td.all_consumed.remote(experience_consumer_stage)):
            batch_data, index = ray.get(
                self.td.get_experience.remote(
                    experience_consumer_stage,
                    experience_columns,
                    experience_count,
                    indexes=sorted_indexes.pop(0) if self.rl_config.guarantee_order else None
                )
            )  # cpu数据

            if batch_data and index:
                batch_data = pad_experience(batch_data, pad_token_id)
                if "category" in batch_data.keys():
                    token_level_rewards_list = self._compute_rm_score_with_categories(batch_data, index)
                    if len(token_level_rewards_list) == 0:
                        continue
                    token_level_rewards = torch.cat(token_level_rewards_list)
                else:
                    token_level_rewards, metrics = compute_verifier_score(batch_data, self.megatron_config,
                                                                          self.rl_config,
                                                                          self.hf_tokenizer, pad_token_id)
                
                    for key, value in metrics.items():
                        ray.get(self.td.update_metrics.remote(key, value=value, cumulate=True))

                output = {"rm_scores": token_level_rewards, "token_level_rewards": token_level_rewards}
                self.td.put_experience.remote(data_dict=output, indexes=index)
