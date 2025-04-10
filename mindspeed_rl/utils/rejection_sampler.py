# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
from typing import List, Dict, Any
from tqdm import tqdm


def filtering_by_rules(input_data: List[Dict[str, Any]],
                       gt_answer_key: str,
                       response_key: str,
                       verifier_parallel: int = 4,
                       verifier_function: List[str] = ["acc"],
                       verifier_weight: List[float] = [1.0],
                       verifier_timeout: int = 300,
                       accept_score: float = 0.5
                       ):
    """
    拒绝采样function，对同一个prompt保留得分最高的回复
    """
    from types import SimpleNamespace
    from mindspeed_rl.models.rule_verifier import verifier
    labels = {}
    labels["labels"] = [data[gt_answer_key] for data in input_data]
    responses = [data[response_key] for data in input_data]

    config = SimpleNamespace()
    config.verifier_parallel = verifier_parallel
    config.verifier_function = verifier_function
    config.verifier_weight = verifier_weight
    config.verifier_timeout = verifier_timeout

    scores, reward = verifier(responses, labels, config)

    output_dataset = []
    for example, score in zip(input_data, scores):
        example["rule_score"] = score
        if score >= accept_score:
            example['select'] = True
        else:
            example['select'] = False
        output_dataset.append(example)
    output_dataset = list(filter(lambda item: item["select"], output_dataset))
    return output_dataset


def rejection_sampling_processor(data: List[Dict[str, Any]], input_key: str, response_key: str):
    """
    拒绝采样function，对同一个prompt保留得分最高的回复
    """
    out = {}
    for item in tqdm(data, desc="Rejection Sampling process...."):
        prompt = item[input_key]
        response = item[response_key]
        reward = item["reward"]

        if reward > 0:
            if prompt not in out:
                out[prompt] = {"response": response, "reward": reward}
            elif reward > out[prompt]["reward"]:
                out[prompt]["reward"] = reward
                out[prompt]["response"] = response

    return [{"prompt": k, "response": v["response"], "reward": v["reward"]} for k, v in out.items()]
