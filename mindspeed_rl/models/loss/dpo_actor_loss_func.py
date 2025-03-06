#!/user/bin/env python3
# -*- coding: utf-8 -*-
from mindspeed_rl.models.loss import LossFuncFactory
from mindspeed_rl.models.loss.base_loss_func import BaseLossFunc
import torch
from typing import Dict, Tuple
from mindspeed_rl.trainer.utils.core_algos import find_first_eos_index
from mindspeed_rl.utils.utils import compute_log_probs
import mindspeed_rl.utils.torch_functional as F

## TODO DPO算法适配

@LossFuncFactory.register_loss('ray_online_dpo', 'actor')
class DPOActorLossFunc(BaseLossFunc):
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
        """calculate the policy loss"""
        args = get_args()
        scores = batch['rm_scores']
        responses = batch['responses']
        device = responses.device
        ref_logprobs = batch['ref_log_prob']
        response_length = responses.size(1)
        attention_mask = batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        num_examples = responses.shape[0] // 2

        actual_start = torch.arange(responses.size(0), device=responses.device)
        tokenizer = get_tokenizer()
        score_first_eos_index, reward_first_eos_index = find_first_eos_index(responses, tokenizer.eos_token_id)

        scores = scores[[actual_start, score_first_eos_index]]
        contain_eos_token = torch.any(responses == tokenizer.eos_token_id, dim=-1)
        if args.missing_eos_penalty is not None:
            scores[~contain_eos_token] -= args.missing_eos_penalty
            batch['rm_scores'] = scores
        first_half, second_half = self._split_two_prompts(scores)

        mask = first_half >= second_half
        num_examples_range = torch.arange(num_examples, device=device)
        chosen_indices = num_examples_range + (~mask * num_examples)
        rejected_indices = num_examples_range + (mask * num_examples)
        # Build tensor so that the first half is the chosen examples and the second half the rejected examples
        cr_indices = torch.cat((chosen_indices, rejected_indices), dim=0)  # cr = chosen and rejected
        logits = output[:, -response_length - 1:-1]
        _, _, log_prob = compute_log_probs(logits, responses, per_token=True)

        cr_logprobs = log_prob[cr_indices]
        cr_ref_logprobs = ref_logprobs[cr_indices]

        # mask out the padding tokens
        padding_mask = ~response_mask.bool()
        cr_padding_mask = padding_mask[cr_indices]

        cr_logprobs_sum = (cr_logprobs * ~cr_padding_mask).sum(1)
        cr_ref_logprobs_sum = (cr_ref_logprobs * ~cr_padding_mask).sum(1)

        # Split the chosen and rejected examples
        chosen_logprobs_sum, rejected_logprobs_sum = self._split_two_prompts(cr_logprobs_sum)
        chosen_ref_logprobs_sum, rejected_ref_logprobs_sum = self._split_two_prompts(cr_ref_logprobs_sum)
        pi_logratios = chosen_logprobs_sum - rejected_logprobs_sum
        ref_logratios = chosen_ref_logprobs_sum - rejected_ref_logprobs_sum

        logits = pi_logratios - ref_logratios

        if args.dpo_loss_type == "sigmoid":
            losses = -F.logsigmoid(self.beta * logits)
        elif args.dpo_loss_type == "ipo":
            losses = (logits - 1 / (2 * self.beta)) ** 2
        else:
            raise NotImplementedError(f"invalid loss type {self.loss_type}")

        loss = losses.mean()
        chosen_rewards = self.beta * (chosen_logprobs_sum - chosen_ref_logprobs_sum)
        rejected_rewards = self.beta * (rejected_logprobs_sum - rejected_ref_logprobs_sum)

        stats = {
            'actor/pg_loss': loss.detach().item(),
            'beta': self.beta,
            'logps/chosen': chosen_logprobs_sum.mean().detach().item(),
            'logps/rejected': rejected_logprobs_sum.mean().detach().item(),
            'rewards/chosen': chosen_rewards.mean().detach().item(),
            'rewards/rejected': rejected_rewards.mean().detach().item(),
        }
        return loss, stats

    @staticmethod
    def _split_two_prompts(origin_tensor):
        origin_tensor = origin_tensor.reshape(-1, 2)
        first_half, second_half = origin_tensor.split(1, dim=1)
        return first_half.reshape(-1), second_half.reshape(-1)
