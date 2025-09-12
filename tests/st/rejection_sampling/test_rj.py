# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
import gc
import time
from typing import Dict, Any
import math

import hydra
import ray
from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

if not ray.is_initialized():
    ray.init()

from mindspeed_rl.datasets.infer_dataset import load_datasets
from mindspeed_rl.config_cls.rejection_sampling_config import RejectionSamplingConfig
from mindspeed_rl.models.vllm_gen_rm import RayGenRM
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.utils.rejection_sampler import rejection_sampling_processor, filtering_by_rules

logger = Loggers('rejection_sampling')


def clean_up():
    destroy_model_parallel()
    destroy_distributed_environment()
    gc.collect()


def parse_config(config: Dict):
    """
    解析配置，提取拒绝采样配置、vllm推理配置。

    config: 输入的全局配置字典。
    return: 拒绝采样配置、vllm推理配置。
    """
    rj_config = RejectionSamplingConfig(config.get("rj_config"))
    infer_config = rj_config.sampling_config
    return rj_config, infer_config


def batch_rm_rejection_sampling(rj_config: RejectionSamplingConfig, infer_config: Dict[str, Any]) -> None:
    """
    用ray启动多个生成式奖励模型实例进行拒绝采样
    """
    data = load_datasets(
        rj_config.dataset_path,
        probabilities=None,
        seed=infer_config.seed,
        max_count=rj_config.max_samples
    )

    input_key = rj_config.map_keys.get("prompt")
    gt_answer_key = rj_config.map_keys.get("gt_answer")
    response_key = rj_config.map_keys.get("response")
    if rj_config.filter_by_rules:
        data = filtering_by_rules(data, gt_answer_key, response_key,
                                  rj_config.verifier_parallel,
                                  rj_config.verifier_function,
                                  rj_config.verifier_weight,
                                  rj_config.verifier_timeout,
                                  rj_config.accept_score)

    batches = []
    for i in range(0, len(data), math.ceil(len(data) / rj_config.num_vllm_instances)):
        batches.append(data[i:i + math.ceil(len(data) / rj_config.num_vllm_instances)])

    rm_instances = []
    for _ in range(rj_config.num_vllm_instances):
        rm_instances.append(
            RayGenRM.options(resources={"NPU": infer_config.infer_tensor_parallel_size})
            .remote(
                model_path=rj_config.model_path,
                infer_tensor_parallel_size=infer_config.infer_tensor_parallel_size,
                seed=infer_config.seed,
                max_num_seqs=infer_config.max_num_seqs,
                max_new_tokens=infer_config.max_new_tokens,
                top_p=infer_config.top_p,
                top_k=infer_config.top_k,
                temperature=infer_config.temperature,
                repetition_penalty=infer_config.repetition_penalty,
                map_keys=rj_config.map_keys,
                use_ground_truth_answer=rj_config.use_ground_truth_answer,
            )
        )

    for rm_ins in rm_instances:
        rm_ins.init_vLLM.remote()

    outputs = ray.get([rm_ins.run_rm_judge.remote(batches[i]) for i, rm_ins in enumerate(rm_instances)])
    outputs = [item for output in outputs for item in output]

    res = rejection_sampling_processor(outputs, input_key, response_key)

    del rm_instances

    return res


@hydra.main(config_path='./', config_name='rj_qwen25_7b', version_base=None)
def main(config):
    rj_config, infer_config = parse_config(config)
    a = time.time()

    if rj_config.task == "rejection_sampling":
        data_path = None
        if 'rejection_sampling' in rj_config.dataset_path:
            data_path = rj_config.dataset_path

        try:
            if data_path:
                result = batch_rm_rejection_sampling(rj_config, infer_config)
                logger.info('\n rejection sampling result length: {}'.format(len(result)))
                logger.info('\n rejection sampling result: {}'.format(result))
        except Exception as e:
            logger.info(e)

    logger.info(f'Rejection Sampling Running Time:, {time.time() - a}')

    clean_up()


if __name__ == '__main__':
    main()
