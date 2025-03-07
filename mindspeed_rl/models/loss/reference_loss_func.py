# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
from mindspeed_rl.models.loss import LossFuncFactory, BaseLossFunc
import torch
from typing import Dict, Tuple


@LossFuncFactory.register_loss('ray_grpo', 'reference')
@LossFuncFactory.register_loss('ray_ppo', 'reference')
class ReferenceLossFunc(BaseLossFunc):
    def __init__(self):
        self.clip_ratio = 0.2
        super(ReferenceLossFunc, self).__init__()

    def add_loss_meta_info(self, meta_info: Dict):
        super().add_loss_meta_info(meta_info)

    def compute_loss(self, output: torch.Tensor,
                     batch: Dict[str, torch.Tensor],
                     forward_only=False, non_loss_data=True) -> Tuple[torch.Tensor, Dict]:
        # compute log probs
        log_probs = super().compute_log_probs(output=output, batch=batch)
        if forward_only:
            return log_probs
