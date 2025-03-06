#!/user/bin/env python3
# -*- coding: utf-8 -*-
from mindspeed_rl.models.loss import LossFuncFactory
from mindspeed_rl.models.loss.base_loss_func import BaseLossFunc
import torch
from typing import Dict, Tuple

from mindspeed_rl.utils.torch_functional import clip_by_value, masked_mean


@LossFuncFactory.register_loss('ray_ppo','critic')
class PPOCriticLossFunc(BaseLossFunc):
    def __init__(self):
        pass

    def add_loss_meta_info(self, meta_info: Dict):
        pass

    def compute_loss(self, output: torch.Tensor,
                     batch: Dict[str, torch.Tensor],
                     forward_only=False) -> Tuple[torch.Tensor, Dict]:
        """
        计算损失函数，子类必须实现。
        :param output: 模型的输出 logits。
        :param batch: 输入数据，包含 responses、attention_mask 等。
        :param forward_only
        :return: 损失值和统计信息。
        """
        if forward_only:
            return output
        responses = batch['responses']
        response_length = responses.size(1)
        attention_mask = batch['attention_mask']
        eos_mask = attention_mask[:, -response_length:]
        eos_p1_index = torch.min(torch.cumsum(eos_mask, dim=-1)[:, -1],
                                 torch.tensor(eos_mask.shape[1], device=eos_mask.device))
        eos_mask[:, eos_p1_index] = 1

        clip_range_value = self.args.cliprange_value
        curr_values = output.squeeze(-1)
        curr_values = curr_values[:, -response_length - 1:-1]
        curr_values = torch.masked_fill(curr_values, ~eos_mask, 0)

        returns = batch['returns']

        if clip_range_value > 0.0:
            prev_values = batch['values']
            vp_red_clipped = clip_by_value(curr_values, prev_values - clip_range_value, prev_values + clip_range_value)
            vf_losses1 = (vp_red_clipped - returns) ** 2
        else:
            vf_losses1 = torch.tensor(0.0).to(curr_values.device)

        vf_losses2 = (curr_values - returns) ** 2

        vf_loss = 0.5 * masked_mean(torch.max(vf_losses1, vf_losses2), eos_mask)
        vf_clipfrac = masked_mean(torch.gt(vf_losses2, vf_losses1).float(), eos_mask)

        stats = {
            'critic/vf_loss': vf_loss.detach().item(),
            'critic/vf_clipfrac': vf_clipfrac.detach().item(),
            'critic/vpred_mean': masked_mean(curr_values, eos_mask).detach().item(),
        }

        return vf_loss, stats