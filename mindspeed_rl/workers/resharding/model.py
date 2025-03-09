# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from dataclasses import dataclass


@dataclass
class PPConfig:
    pp_rank: int
    vpp_rank: int
    pp_size: int
    vpp_size: int


def normalize_pp_vpp_params(params, num_hidden_layers, layer_name='layers'):
    """
    Normalize the pp vpp params into a complete named parameters.
    This is useful when gathering parameters from pp ranks and passing them to a model without pp.

    params: List[List[Dict[str, param]]]
        params contains a list of pp, with a list of vpp named_parameters in each vpp chunk.
    output: Dict[str, param]

    """

    def normalize_model_name(name, pp_cfg, num_layers):
        """
        Transform the model name in each model_chunk in each pp stage into the name in inference engine
        """
        if pp_cfg.vpp_size > 1:
            layers_per_pp = num_layers // pp_cfg.pp_size
            layers_per_vpp = layers_per_pp // pp_cfg.vpp_size
            pp_offset = layers_per_vpp * pp_cfg.pp_rank
            vpp_offset = (layers_per_vpp * pp_cfg.pp_size) * pp_cfg.vpp_rank
            layer_offset = pp_offset + vpp_offset
        else:
            layers_per_pp = num_layers // pp_cfg.pp_size
            layer_offset = layers_per_pp * pp_cfg.pp_rank

        if layer_name in name:  # belong to an intermediate layer
            split_name = name.split('.')
            # find the num next to split_name
            for i, name in enumerate(split_name):
                if name == layer_name:
                    break
            layer_num_idx = i + 1
            # check the name
            if len(split_name) < layer_num_idx + 1 or not split_name[layer_num_idx].isdigit():
                raise ValueError(f'split_name = {split_name}')
            # increment layer_num_idx by layer_offset
            split_name[layer_num_idx] = str(int(split_name[layer_num_idx]) + layer_offset)
            name = '.'.join(split_name)  # weight name in inference_tp_model
        return name

    normalized_name_to_param = {}
    for param_list in params:
        for param_dict in param_list:
            for name, param in param_dict.items():
                normalized_name_to_param[name] = param

    return normalized_name_to_param

