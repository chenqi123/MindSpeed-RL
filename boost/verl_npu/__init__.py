from verl_npu.workers.rollout.vllm_rollout.vllm_rollout_spmd import patch_vllm_rollout_spmd
from verl_npu.models.mcore.registry import patch_mcore_registry


def adapt_verl_to_ascend():
    from mindspeed import megatron_adaptor

    patch_mcore_registry()
    patch_vllm_rollout_spmd()

adapt_verl_to_ascend()
