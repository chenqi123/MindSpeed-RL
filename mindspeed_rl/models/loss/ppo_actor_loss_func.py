#!/user/bin/env python3
# -*- coding: utf-8 -*-
from mindspeed_rl.models.loss import LossFuncFactory
from mindspeed_rl.models.loss.base_loss_func import BaseLossFunc
import torch
from typing import Dict, Tuple

from mindspeed_rl.utils.utils import compute_log_probs
import mindspeed_rl.utils.torch_functional as F


@LossFuncFactory.register_loss('ray_ppo', 'actor')
class PPOActorLossFunc(BaseLossFunc):
    def __init__(self):
        self.clip_ratio = 0.2

    def add_loss_meta_info(self, meta_info: Dict):
        if meta_info is None:
            return
        if "clip_ratio" in meta_info.keys():
            self.clip_ratio = float(meta_info["clip_ratio"])

    @staticmethod
    def _get_policy_loss_input(output: torch.Tensor, batch: Dict[str, torch.Tensor]):
        responses = batch['responses']
        response_length = responses.size(1)
        attention_mask = batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        old_log_prob = batch['old_log_probs']
        advantages = batch['advantages']
        return response_mask, old_log_prob, advantages

    def compute_loss(self, output: torch.Tensor,
                     batch: Dict[str, torch.Tensor],
                     forward_only=False, non_loss_data=True) -> Tuple[torch.Tensor, Dict]:
        """
        计算损失函数，子类必须实现。
        :param output: 模型的输出 logits。
        :param batch: 输入数据，包含 responses、attention_mask 等。
        :param forward_only
        :return: 损失值和统计信息。
        """
        # compute log probs
        log_probs = super().compute_log_probs(output=output, batch=batch)
        if forward_only:
            return log_probs

        response_mask, old_log_prob, advantages = self._get_policy_loss_input(output, batch)
        pg_loss, pg_clip_frac, ppo_kl = self._compute_ppo_policy_loss(old_log_prob=old_log_prob,
                                                                      log_prob=log_probs,
                                                                      advantages=advantages,
                                                                      eos_mask=response_mask,
                                                                      cliprange=self.clip_ratio)
        policy_loss = pg_loss
        # return loss and stats
        stats = {
            'actor/pg_loss': abs(pg_loss.detach().item()),
            'actor/pg_clipfrac': pg_clip_frac.detach().item(),
            'actor/ppo_kl': ppo_kl.detach().item()
        }
        return policy_loss, stats

    @staticmethod
    def _compute_ppo_policy_loss(old_log_prob, log_prob, advantages, eos_mask, clip_range):
        """
        Args:
            old_log_prob: `(torch.Tensor)`
                shape: (bs, response_length)
            log_prob: `(torch.Tensor)`
                shape: (bs, response_length)
            advantages: `(torch.Tensor)`
                shape: (bs, response_length)
            eos_mask: `(torch.Tensor)`
                shape: (bs, response_length)
            clip_range: (float)
                The clip range used in PPO. See https://arxiv.org/abs/1707.06347

        Returns:
            pg_loss: `a scalar torch.Tensor`
                policy gradient loss computed via PPO
            pg_clipfrac: (float)
                a float number indicating the fraction of policy gradient loss being clipped

        """
        negative_approx_kl = log_prob - old_log_prob
        ratio = torch.exp(negative_approx_kl)
        ppo_kl = F.masked_mean(-negative_approx_kl, eos_mask)

        pg_losses = -advantages * ratio
        pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)

        pg_loss = F.masked_mean(torch.max(pg_losses, pg_losses2), eos_mask)
        pg_clip_frac = F.masked_mean(torch.gt(pg_losses2, pg_losses).float(), eos_mask)
        return pg_loss, pg_clip_frac, ppo_kl
