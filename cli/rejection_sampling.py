# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
import gc
from typing import Dict, Any

import hydra
import math
import ray
import jsonlines
from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

if not ray.is_initialized():
    ray.init()

from mindspeed_rl import get_tokenizer
from mindspeed_rl.models.vllm_infer import RayInferActor
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.config_cls.rejection_sampling_config import RejectionSamplingConfig
from mindspeed_rl.datasets.infer_dataset import load_datasets, PromptGtAnswerDataset
from mindspeed_rl.models.vllm_gen_rm import RayGenRM
from mindspeed_rl.utils.rejection_sampler import filtering_by_rules, rejection_sampling_processor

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


def batch_generate_vllm(rj_config: RejectionSamplingConfig, infer_config: Dict[str, Any]) -> None:
    """
    用ray启动多个vllm实例进行批量推理，保存prompt、response、gt_answer
    """
    tokenizer = get_tokenizer(rj_config.model_path)

    prompts_data = load_datasets(
        rj_config.dataset_path,
        rj_config.probabilities,
        seed=infer_config.seed
    )

    if rj_config.iter is None or rj_config.iter < 0:
        prompts_data = prompts_data.select(range(min(rj_config.max_samples, len(prompts_data))))
    else:
        start_idx = rj_config.iter * rj_config.rollout_batch_size
        end_idx = start_idx + rj_config.rollout_batch_size
        prompts_data = prompts_data.select(range(start_idx, min(end_idx, len(prompts_data))))

    data = PromptGtAnswerDataset(prompts_data, tokenizer, rj_config.map_keys,
                                 rj_config.apply_chat_template, input_template=rj_config.input_template)
    data = list(data)
    batches = []
    for i in range(0, len(data), math.ceil(len(data) / rj_config.num_vllm_instances)):
        batches.append(data[i:i + math.ceil(len(data) / rj_config.num_vllm_instances)])

    prompts = [[item["prompt"] for item in batch] for batch in batches]
    gt_answers = [[item["gt_answer"] for item in batch] for batch in batches]

    vllm_instances = []
    for _ in range(rj_config.num_vllm_instances):
        vllm_instances.append(
            RayInferActor.options(resources={"NPU": infer_config.infer_tensor_parallel_size})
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
            )
        )

    for vllm_ins in vllm_instances:
        vllm_ins.init_vLLM.remote()

    outputs = ray.get([vllm_ins.generate_sequences.remote(prompts[i] * rj_config.best_of_n) for i, vllm_ins in
                       enumerate(vllm_instances)])

    output_dataset = []
    for i in range(rj_config.num_vllm_instances):
        for output, gt_answer in zip(outputs[i], gt_answers[i] * rj_config.best_of_n):
            prompt = output.prompt
            output = output.outputs[0].text
            output_dataset.append({"prompt": prompt, "response": output, "gt_answer": gt_answer})

    with jsonlines.open(rj_config.output_path, mode="w") as writer:
        writer.write_all(output_dataset)

    del vllm_instances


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
    if rj_config.save_rm_judgement:
        with jsonlines.open(rj_config.rm_judgement_path, mode="w") as writer:
            writer.write_all(outputs)

    res = rejection_sampling_processor(outputs, input_key, response_key)

    with jsonlines.open(rj_config.output_path, mode="w") as writer:
        writer.write_all(res)

    print(f"Processing complete and data saved to '{rj_config.output_path}'.")

    del rm_instances


@hydra.main(config_path='../configs', config_name='batch_generate_vllm_qwen25_7b', version_base=None)
def main(config):
    rj_config, infer_config = parse_config(config)

    if rj_config.task == "generate_vllm":
        batch_generate_vllm(rj_config, infer_config)
    elif rj_config.task == "rejection_sampling":
        batch_rm_rejection_sampling(rj_config, infer_config)
    else:
        logger.info(
            "Invalid or missing '--task' argument. Please specify either 'vllm_generate' or 'rejection_sampling'.")

    clean_up()


if __name__ == '__main__':
    main()
