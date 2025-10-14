# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
Single Process Actor
"""

import logging
import os

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.device import get_device_name, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig

from scipy.stats import kendalltau  
import numpy as np  

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()

    # 添加 predictor scorer 初始化  
        self.predictor_scorer = self._build_predictor_scorer()  

    def _build_predictor_scorer(self):  
        """构建预测头网络，接受模型最后一层的 hidden size"""  
        # 获取模型的 hidden size  
        if hasattr(self.actor_module, 'config'):  
            hidden_size = self.actor_module.config.hidden_size  
        elif hasattr(self.actor_module, 'module') and hasattr(self.actor_module.module, 'config'):  
            hidden_size = self.actor_module.module.config.hidden_size  
        else:  
            hidden_size = 4096  # 默认值  
        
        # 创建简单的线性层作为 scorer  
        scorer = nn.Linear(hidden_size, 1, bias=False)  
        scorer = scorer.to(next(self.actor_module.parameters()).device)  
        # 广播初始权重到所有 ranks  
        if torch.distributed.is_initialized():  
            for param in scorer.parameters():  
                torch.distributed.broadcast(param.data, src=0)  
        return scorer  

    def _forward_micro_batch(
        self, micro_batch, temperature, calculate_entropy=False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            if "image_bound" in micro_batch["multi_modal_inputs"][0]:  # minicpm-o logic
                for key in micro_batch["multi_modal_inputs"][0].keys():
                    multi_modal_inputs[key] = [inputs[key] for inputs in micro_batch["multi_modal_inputs"]]
            else:
                for key in micro_batch["multi_modal_inputs"][0].keys():
                    multi_modal_inputs[key] = torch.cat(
                        [inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0
                    )

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch.keys()
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    output_hidden_states=True,  
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(
                                self.compute_entropy_from_logits, logits_rmpad
                            )

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                # print(f'beforepadlog_probs{log_probs.shape}')
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )
                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                # print(f'log_probs{log_probs.shape}')
            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    output_hidden_states=True,  
                    **extra_args,
                )  # prevent model thinks we are generating
                # full_hidden_states = output.hidden_states[-1]
                # print(f'ref_full_hidden{full_hidden_states}')
                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    # print(f'full_log_probs{log_probs}')
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)

            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)
        # print(f"ref Input data shape: {data.batch['input_ids'].shape}")    
        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)
        # print(f'log_probs_lst{log_probs_lst[0].shape} {len(log_probs_lst)}')
        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)
        # print(f'log_probs_lstafter_concat{log_probs.shape} ')
        return log_probs, entropys


    def compute_predictor_score(self, data: DataProto):    
        """计算预测分数，使用主模型获取 hidden states"""    
        self.actor_module.eval()   

        print(f"Actor module training mode: {self.actor_module.training}")    
        print(f"Predictor scorer training mode: {self.predictor_scorer.training}")    
        
        micro_batch_size = data.meta_info["micro_batch_size"]    
        temperature = data.meta_info["temperature"]    
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]  
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()  
    
        select_keys = ["input_ids", "attention_mask", "position_ids"]    
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []  
        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)  
        
        # 检查数据形状和内容    
        # print(f"Input data shape: {data.batch['input_ids'].shape}")    
        
        ##  检查是否有重复的prompt    
        # input_ids = data.batch['input_ids']    
        # for i in range(0, len(input_ids), 4):    
        #     if i + 3 < len(input_ids):    
        #         # 检查每4个样本是否相同    
        #         group = input_ids[i:i+4]    
        #         are_same = torch.all(group[0] == group[1]) and torch.all(group[0] == group[2]) and torch.all(group[0] == group[3])    
        #         print(f"Group {i//4}: samples are {'same' if are_same else 'different'}")  
        
        if use_dynamic_bsz:  
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size  
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)  
        else:  
            micro_batches = data.split(micro_batch_size)  
    
        import os    
        os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"  
        from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad_and_slice_inputs  
        from verl.utils.device import get_device_id, get_device_name   
        hidden_states_list = []  
        for micro_batch in micro_batches:    
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}  
            with torch.no_grad():    
                hidden_states = self._forward_predictor_micro_batch(model_inputs, temperature)    
                hidden_states_list.append(hidden_states)    
        
        # 合并所有 hidden states  
        all_hidden_states = torch.concat(hidden_states_list, dim=0)  # [total_batch_size, hidden_size]  
        
        # 在这里计算分数  
        device_id = get_device_id()    
        if next(self.predictor_scorer.parameters()).device != torch.device(f"{get_device_name()}:{device_id}"):    
            self.predictor_scorer = self.predictor_scorer.to(device_id)  
        
        scores = self.predictor_scorer(all_hidden_states)  # [total_batch_size, 1]  
        # print(f'Final scores shape: {scores.shape}')  
        # print(f'Final scores: {scores.squeeze(-1)}')  
        
        return scores.squeeze(-1)  # [total_batch_size]  
    

    def _forward_predictor_micro_batch(self, micro_batch, temperature):      
        from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs  
        if is_cuda_available:    
            from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input    
        elif is_npu_available:    
            from transformers.integrations.npu_flash_attention import (    
                index_first_axis,    
                pad_input,    
                rearrange,    
                unpad_input,    
            )     
        
        """处理单个 micro batch，参考 dp_actor 的完整实现"""      
        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):     
            input_ids = micro_batch["input_ids"]      
            batch_size, seqlen = input_ids.shape  
            attention_mask = micro_batch["attention_mask"]      
            position_ids = micro_batch["position_ids"]      
            
            # 处理多模态输入  
            multi_modal_inputs = {}  
            if "multi_modal_inputs" in micro_batch.keys():  
                if "image_bound" in micro_batch["multi_modal_inputs"][0]:  # minicpm-o logic  
                    for key in micro_batch["multi_modal_inputs"][0].keys():  
                        multi_modal_inputs[key] = [inputs[key] for inputs in micro_batch["multi_modal_inputs"]]  
                else:  
                    for key in micro_batch["multi_modal_inputs"][0].keys():  
                        multi_modal_inputs[key] = torch.cat(  
                            [inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0  
                        )  
            
            # 处理 position_ids 的维度（Qwen2VL 的 mrope）  
            if position_ids.dim() == 3:  # qwen2vl mrope  
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)  
    
            if self.use_remove_padding:  
                # 使用 remove padding 优化  
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(  
                    input_ids.unsqueeze(-1), attention_mask  
                )  
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)  
    
                # unpad position_ids  
                if position_ids.dim() == 3:  
                    position_ids_rmpad = (  
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)  
                        .transpose(0, 1)  
                        .unsqueeze(1)  
                    )  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)  
                else:  
                    position_ids_rmpad = index_first_axis(  
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices  
                    ).transpose(0, 1)  
    
                # 处理多模态输入的 unpadding  
                if "image_bound" in multi_modal_inputs:  
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo  
                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(  
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs  
                    )  
    
                # Ulysses 序列并行处理  
                if self.ulysses_sequence_parallel_size > 1:  
                    is_vlm_model = "multi_modal_inputs" in micro_batch.keys()  
                    if is_vlm_model:  
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(  
                            input_ids_rmpad,  
                            position_ids_rmpad=position_ids_rmpad,  
                            sp_size=self.ulysses_sequence_parallel_size,  
                        )  
                    else:  
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(  
                            input_ids_rmpad,  
                            position_ids_rmpad=position_ids_rmpad,  
                            sp_size=self.ulysses_sequence_parallel_size,  
                        )  
                    # input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                    #     input_ids_rmpad_rolled,
                    #     position_ids_rmpad=None,
                    #     sp_size=self.ulysses_sequence_parallel_size,
                    # )
    
                # 模型前向传播  
                output = self.actor_module(  
                    input_ids=input_ids_rmpad,  
                    attention_mask=None,  # remove padding 时不需要 attention_mask  
                    position_ids=position_ids_rmpad,  
                    **multi_modal_inputs,  
                    output_hidden_states=True,  
                    use_cache=False,  
                )  
                full_hidden_states = output.hidden_states[-1]
                # print(f'full_hidden{full_hidden_states}')
                # 获取 hidden states 并处理  
                if hasattr(output, 'hidden_states') and output.hidden_states is not None:  
                    last_hidden_states = output.hidden_states[-1].squeeze(0)  # (total_nnz, hidden_size)  
                    
                    # Ulysses 序列并行的 gather  
                    if self.ulysses_sequence_parallel_size > 1:  
                        last_hidden_states = gather_outputs_and_unpad(  
                            last_hidden_states,  
                            gather_dim=0,  
                            unpad_dim=0,  
                            padding_size=pad_size,  
                        )  
                    # print(f'last_hidden{last_hidden_states}')
                    # 恢复到原始形状  
                    full_hidden_states = pad_input(  
                        hidden_states=last_hidden_states.unsqueeze(-1),  
                        indices=indices,  
                        batch=batch_size,  
                        seqlen=seqlen,  
                    )  
                    full_hidden_states = full_hidden_states.squeeze(-1)  # [batch_size, seq_len, hidden_size]  
                    # print(f'full_hidden{full_hidden_states}')
            else:  
                # 标准处理（不使用 remove padding）  
                output = self.actor_module(  
                    input_ids=input_ids,  
                    attention_mask=attention_mask,  
                    position_ids=position_ids,  
                    **multi_modal_inputs,  
                    output_hidden_states=True,  
                    use_cache=False,  
                )  
                full_hidden_states = output.hidden_states[-1]
                # print(f'full_hidden{full_hidden_states}')                
                if hasattr(output, 'hidden_states') and output.hidden_states is not None:  
                    full_hidden_states = output.hidden_states[-1]  # [batch_size, seq_len, hidden_size]  
            
            # 提取最后一个有效 token 的 hidden states  
            eos_mask_idx = torch.argmax(position_ids * attention_mask, dim=-1)  # (batch_size,)  
            last_token_hidden = full_hidden_states[torch.arange(batch_size), eos_mask_idx]  
            # print(f'last_token_hidden_shape{last_token_hidden.shape}')
            return last_token_hidden

    def listMLE(self, y_pred, y_true, eps=1e-10, padded_value_indicator=-1):  
        """
        ListMLE loss function - for Learning-to-Rank
        """
        # Shuffle randomly to break ties

        random_indices = torch.randperm(y_pred.shape[-1])  
        y_pred_shuffled = y_pred[:, random_indices].float()  
        y_true_shuffled = y_true[:, random_indices].float()  

        y_true_sorted, indices = y_true_shuffled.sort(descending=True, dim=-1)  
        mask = y_true_sorted == padded_value_indicator  

        preds_sorted_by_true = torch.gather(y_pred_shuffled, dim=1, index=indices)  
        preds_sorted_by_true = preds_sorted_by_true.masked_fill(mask, -1e9)  

        max_pred_values, _ = preds_sorted_by_true.max(dim=1, keepdim=True)  
        preds_sorted_by_true_minus_max = preds_sorted_by_true - max_pred_values  

        cumsums = torch.cumsum(preds_sorted_by_true_minus_max.exp().flip(dims=[1]), dim=1).flip(dims=[1])  
        observation_loss = torch.log(cumsums + eps) - preds_sorted_by_true_minus_max  
        observation_loss = observation_loss.masked_fill(mask, 0.0)  
        return torch.mean(torch.sum(observation_loss, dim=1)) 

    def update_predictor(self, data: DataProto):  
        # """微调预测头，使用 LISTMLE 损失"""  

        # 设置训练模式  
        # 在 update_predictor 开始时  
        torch.manual_seed(42)  
        np.random.seed(42)  
        if torch.cuda.is_available():  
            torch.cuda.manual_seed_all(42)
        self.actor_module.eval()  # 主模型保持 eval 模式  
        # if hasattr(self, 'predictor_scorer'):  
        #     self.predictor_scorer.train()  # 只有预测头进入训练模式  
        
        from verl.utils.torch_functional import get_cosine_schedule_with_warmup  
        
        predictor_optimizer = torch.optim.Adam(  
            self.predictor_scorer.parameters(),  
            lr=3e-5,  
            weight_decay=1e-4  
        )  
          
        # 收集所有 hidden states 和 response lengths（使用现有逻辑）  
        select_keys = ["input_ids", "attention_mask", "position_ids", "response_lengths"]  
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()  
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []  
        
        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)  
        
        # 使用现有的批处理逻辑收集数据  
        micro_batch_size = data.meta_info.get("micro_batch_size")  
        use_dynamic_bsz = data.meta_info.get("use_dynamic_bsz", False)  
        
        if use_dynamic_bsz:  
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size  
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)  
        else:  
            micro_batches = data.split(micro_batch_size)  
        
        hidden_states_list = []  
        response_lengths_list = []  
        
        for micro_batch in micro_batches:  
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}  
            
            with torch.no_grad():  
                hidden_states = self._forward_predictor_micro_batch(model_inputs, temperature=1.0)  
                hidden_states_list.append(hidden_states)  
            
            # response_mask = model_inputs["response_mask"]  
            response_lengths = model_inputs["response_lengths"]  
            response_lengths_list.append(response_lengths)  
        
        all_hidden_states = torch.concat(hidden_states_list, dim=0)  
        all_response_lengths = torch.concat(response_lengths_list, dim=0)  

        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:  
            # 获取 DP group  
            dp_group = torch.distributed.group.WORLD  # 或者使用具体的 DP group  
            dp_size = torch.distributed.get_world_size()  
            
            # 收集所有 ranks 的 hidden states  
            gathered_hidden_states = [torch.empty_like(all_hidden_states) for _ in range(dp_size)]  
            torch.distributed.all_gather(gathered_hidden_states, all_hidden_states, group=dp_group)  
            
            # 合并所有 DP ranks 的数据  
            all_hidden_states = torch.cat(gathered_hidden_states, dim=0)  
            
            # 同样处理 response_lengths  
            # all_response_lengths = torch.concat(response_lengths_list, dim=0)  
            gathered_response_lengths = [torch.empty_like(all_response_lengths) for _ in range(dp_size)]  
            torch.distributed.all_gather(gathered_response_lengths, all_response_lengths, group=dp_group)  
            all_response_lengths = torch.cat(gathered_response_lengths, dim=0)        
        label_group_size=100
        all_response_lengths = all_response_lengths / label_group_size
        # 创建 DataLoader 进行 shuffle  
        from torch.utils.data import TensorDataset, DataLoader  
        
        dataset = TensorDataset(all_hidden_states, all_response_lengths)  
        dataloader = DataLoader(  
            dataset,   
            batch_size=32,  # 可以根据需要调整  
            shuffle=True,   # 启用 shuffle  
            drop_last=False  
        )  
        if hasattr(self, 'predictor_scorer') and torch.distributed.get_rank() == 0:  
            print(f"Step : predictor_scorer weight: {self.predictor_scorer.weight.data}")  
            print(f"Step: predictor_scorer weight norm: {self.predictor_scorer.weight.data.norm()}")  
      
        metrics = {}  
        predictor_epochs = 100
        # 针对 100 epoch 调整参数  
        total_steps = len(dataloader) * predictor_epochs  # 你的总 epoch 数  
        num_warmup_steps = int(total_steps * 0.1)  # 10% 作为 warmup  

        predictor_lr_scheduler = get_cosine_schedule_with_warmup(  
            optimizer=predictor_optimizer,  
            num_warmup_steps=num_warmup_steps,  # 约 10 步  
            num_training_steps=total_steps,     # 100 epoch 对应的总步数  
            min_lr_ratio=0.1  
        )
        # 固定 100 个 epoch  
        for epoch in range(predictor_epochs):  
            epoch_loss = 0.0  
            num_batches = 0  
            epoch_kendall_taus = []  # Track Kendall tau for each batch 
            for batch_hidden_states, batch_response_lengths in dataloader:  
                batch_hidden_states.requires_grad_(True)  
                # 预测头前向传播  
                length_predictions = self.predictor_scorer(batch_hidden_states)  
                # print(f'lengthshape{length_predictions.shape} {batch_response_lengths.shape}')
                length_predictions = length_predictions.squeeze().unsqueeze(0)  # [1, batch_size]  
                batch_response_lengths = batch_response_lengths.squeeze().unsqueeze(0)  # [1, batch_size]  
      
                # 计算 LISTMLE 损失  
                loss = self.listMLE(length_predictions, batch_response_lengths)  
                predictor_optimizer.zero_grad()  
                loss.backward()  
                
                # 梯度通信 - 参考 FSDP 的梯度同步模式  
                if isinstance(self.predictor_scorer, FSDP):  
                    # FSDP 会自动处理梯度通信  
                    pass  
                else:  
                    # 对于非 FSDP 模型，手动进行梯度 all-reduce  
                    for param in self.predictor_scorer.parameters():  
                        if param.grad is not None:  
                            torch.distributed.all_reduce(param.grad, op=torch.distributed.ReduceOp.SUM)  
                            param.grad /= torch.distributed.get_world_size()  
                predictor_optimizer.step()  
                
                epoch_loss += loss.item()  
                num_batches += 1  
                if epoch == 0 or epoch == predictor_epochs - 1:  
                    pred_numpy = length_predictions.squeeze().detach().cpu().float().numpy()  
                    true_numpy = batch_response_lengths.squeeze().detach().cpu().float().numpy()
                                    # Only compute if we have more than 1 sample  
                    if len(pred_numpy) > 1:  
                        kendall_tau, p_value = kendalltau(pred_numpy, true_numpy)  
                        if not np.isnan(kendall_tau):  # Handle edge cases  
                            epoch_kendall_taus.append(kendall_tau)  
                # 在每个训练步骤后调用  
                predictor_lr_scheduler.step()


            if epoch == 0 or epoch == predictor_epochs - 1:  
                # 计算 Kendall tau correlation  
                avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0.0  
                avg_kendall_tau = np.mean(epoch_kendall_taus) if epoch_kendall_taus else 0.0  
                # print(f'lengthshape{length_predictions.shape} {batch_response_lengths.shape}')

                print(f"Predictor training epoch {epoch}, avg loss: {avg_epoch_loss:.4f}, avg Kendall tau: {avg_kendall_tau:.4f}") 
        
        metrics.update({  
            "predictor/final_loss": avg_epoch_loss,  
            "predictor/total_epochs": 100,  
            "predictor/total_samples": len(all_hidden_states)  
        })  

        if hasattr(self, 'predictor_scorer') and torch.distributed.get_rank() == 0:  
            print(f"Step: predictor_scorer weight after training: {self.predictor_scorer.weight.data}")  
            print(f"Step : predictor_scorer weight norm after training: {self.predictor_scorer.weight.data.norm()}")  
        return metrics

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")

        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        mini_batches = data.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for micro_batch in micro_batches:
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    response_mask = model_inputs["response_mask"]
                    old_log_prob = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(
                        model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                    )

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    # vanilla -> verl.trainer.ppo.core_algos.compute_policy_loss_vanilla
                    # gpg -> verl.trainer.ppo.core_algos.compute_policy_loss_gpg
                    # clip_cov -> verl.trainer.ppo.core_algos.compute_policy_loss_clip_cov
                    policy_loss_fn = get_policy_loss_fn(loss_mode)
                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        loss_agg_mode=loss_agg_mode,
                        config=self.config,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = model_inputs["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        micro_batch_metrics["actor/kl_loss"] = kl_loss.detach().item()
                        micro_batch_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * (response_mask.shape[0] / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    micro_batch_metrics.update(
                        {
                            "actor/pg_loss": pg_loss.detach().item(),
                            "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                            "actor/ppo_kl": ppo_kl.detach().item(),
                            "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                        }
                    )
                    append_to_dict(metrics, micro_batch_metrics)

                grad_norm = self._optimizer_step()
                mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, mini_batch_metrics)
        self.actor_optimizer.zero_grad()
        return metrics
