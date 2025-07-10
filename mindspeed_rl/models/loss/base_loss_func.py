#!/user/bin/env python3
# -*- coding: utf-8 -*-
from abc import ABC, abstractmethod
from typing import Dict, Tuple

import torch

from mindspeed_rl.utils.compute import compute_log_probs, vocab_parallel_entropy
from mindspeed_rl.utils.pad_process import truncate_middle_and_pad
from mindspeed_rl.utils.remove_padding import postprocess_packed_seqs


class BaseLossFunc(ABC):
    def __init__(self):
        pass

    def add_loss_meta_info(self, meta_info: Dict):
        """
        添加计算loss所需要的超参信息，子类必须实现
        param: meta_info: 超参信息
        """
        pass

    @abstractmethod
    def compute_loss(self, output: torch.Tensor,
                     batch: Dict[str, torch.Tensor],
                     forward_only=False,
                     non_loss_data=True,
                     **kwargs) -> Tuple[torch.Tensor, Dict]:
        """
        计算损失函数，子类必须实现。
        :param output: 模型的输出 logits。
        :param batch: 输入数据，包含 responses、attention_mask 等。
        :param forward_only: 是否只进行前向计算。
        :return: 损失值和统计信息。
        """
        pass

    @staticmethod
    def _get_compute_log_probs_input(output: torch.Tensor, batch: Dict[str, torch.Tensor]):
        if 'responses' not in batch:
            raise ValueError("The responses is None")
        responses = batch['responses']
        truncate_lengths = torch.cat([batch['prompt_length'], batch['prompt_length'] + batch['response_length']], dim=1) - 1
        logits = truncate_middle_and_pad(responses, output, truncate_lengths)
        return responses, logits

    def compute_log_probs(self, output, batch: Dict[str, torch.Tensor], skip_entropy=True, **kwargs):
        if kwargs.get('use_remove_padding', False):
            log_probs = compute_log_probs(output[:, :-1, :],
                                          kwargs.get('packed_seq', None)[:, 1:])
            log_probs = postprocess_packed_seqs(log_probs,
                                                seqlens_in_batch = kwargs.get('seqlens_in_batch', None),
                                                cu_seqlens_padded = kwargs.get('cu_seqlens_padded', None),
                                                seq_len = batch['responses'].shape[-1],
                                                prompt_length=batch['prompt_length'])
            if not skip_entropy:
                entropy = vocab_parallel_entropy(output)
                entropy = postprocess_packed_seqs(entropy,
                                                seqlens_in_batch = kwargs.get('seqlens_in_batch', None),
                                                cu_seqlens_padded = kwargs.get('cu_seqlens_padded', None),
                                                seq_len = batch['responses'].shape[-1],
                                                prompt_length=batch['prompt_length'])
            else:
                entropy = torch.zeros_like(log_probs)
            return log_probs, entropy
        else:
            responses, logits = self._get_compute_log_probs_input(output, batch)
            log_probs = compute_log_probs(logits, responses)
            if not skip_entropy:
                entropy = vocab_parallel_entropy(logits)
            else:
                entropy = torch.zeros_like(log_probs)
            return log_probs, entropy