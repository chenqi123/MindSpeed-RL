import os
import acl
from vllm_ascend import utils
from vllm_ascend.utils import FusedMoEState


def get_fused_moe_state(ep_size: int, with_prefill: bool):
    if '910B' in acl.get_soc_name():
        return FusedMoEState.AllGather
    else:
        if ep_size == 1:
            return FusedMoEState.AllGather
        # NOTE: mc2 need ep_size >= 16 & all2all can't use in torchair graph.
        elif ep_size < 16 or with_prefill:
            return FusedMoEState.All2All
        else:
            return FusedMoEState.MC2
        
utils.get_fused_moe_state = get_fused_moe_state