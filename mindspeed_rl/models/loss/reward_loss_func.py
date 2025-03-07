# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
from mindspeed_rl.models.loss import LossFuncFactory, BaseLossFunc
import torch
from typing import Dict, Tuple


@LossFuncFactory.register_loss('ray_grpo','reward')
@LossFuncFactory.register_loss('ray_ppo','reward')
class RewardLossFunc(BaseLossFunc):
    def __init__(self):
        self.clip_ratio = 0.2
        super(RewardLossFunc, self).__init__()

    def add_loss_meta_info(self, meta_info: Dict):
        super().add_loss_meta_info(meta_info)

    def compute_loss(self,output: torch.Tensor,
                     batch: Dict[str, torch.Tensor],
                     forward_only = False, non_loss_data=True) -> Tuple[torch.Tensor, Dict]:
        return output

