# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
import re
from typing import List, Dict, Any
import ray

from mindspeed_rl.models.vllm_infer import InferActor


class GenRM(InferActor):
    """
    Generative reward model using VLLM for inference.

    Args:
        model_path:  Path of the model.
        infer_tensor_parallel_size: Tensor parallel size during evaluation. (default: 1)
        seed: Random seeds. (default: 1234)
        max_num_seqs: Maximum number of sequences to process simultaneously of vLLM definition. (default: 64)
        max_new_tokens: Length of the output generated text. (default: 2048)
        top_p: The cumulative probability threshold for nucleus sampling. (default: 0.8)
        top_k: The number of highest - probability tokens to consider for sampling. (default: 10)
        temperature: Controls the randomness of predictions by scaling the logits before applying softmax. (default: 1.0)
        repetition_penalty: Control the ratio of repeat content, it will penalize repeating generation. Default is 1 represents no penalty.
        map_keys: Dataset keys mapping, (default: None)
        Whether to use the ground truth answer from the dataset. (default: False)
    """
    def __init__(self,
                 model_path: str,
                 infer_tensor_parallel_size: int = 1,
                 seed: int = 1234,
                 max_num_seqs: int = 64,
                 max_new_tokens: int = 2048,
                 top_p: float = 0.8,
                 top_k: int = 10,
                 temperature: float = 1.0,
                 repetition_penalty: float = 1.0,
                 map_keys: Dict[str, str] = None,
                 use_ground_truth_answer: bool = False,
                 ):
        super(GenRM, self).__init__(model_path,
                                    infer_tensor_parallel_size,
                                    seed,
                                    max_num_seqs,
                                    max_new_tokens,
                                    top_p,
                                    top_k,
                                    temperature,
                                    repetition_penalty)
        self.input_key = map_keys.get("prompt")
        self.response_key = map_keys.get("response")
        self.gt_answer_key = map_keys.get("gt_answer")
        self.use_ground_truth_answer = use_ground_truth_answer

    def process_row_function(self, example):
        """
        处理每行数据，包括提取需要字段，加载生成式奖励模型的评估模版
        """
        prompt_text = example[self.input_key]
        response_text = example[self.response_key]
        if self.use_ground_truth_answer:
            gt_answer_text = example[self.gt_answer_key]
        else:
            gt_answer_text = None

        judgement_prompt = self.apply_gen_rm_template(prompt_text, response_text, gt_answer_text)
        example['judgement_prompt'] = judgement_prompt
        return example

    def get_gen_rm_rewards(self, input_data: List[Dict[str, Any]]):
        """
        对回复进行生成式奖励模型评判，解析评判文本，得到reward分数
        """
        judgement_prompts = [item['judgement_prompt'] for item in input_data]
        judgements = self.generate_sequences(judgement_prompts)

        output_dataset = []
        for example, judgement in zip(input_data, judgements):
            example["judgement"] = judgement.outputs[0].text
            judgement_parsing = re.findall(r'<score>(\s*-?\d+(?:\.\d+)?\s*)</score>', example["judgement"])
            if judgement_parsing:
                example["reward"] = float(judgement_parsing[0])
            else:
                example["reward"] = -1
            output_dataset.append(example)
        return output_dataset

    def apply_gen_rm_template(self, prompt_text: str, response_text: str, ground_truth_answer_text: str) -> str:
        """
        加载生成式奖励模型的评估模版，包括有无正确答案的两套模板
        """
        if ground_truth_answer_text:
            full_input = f"""<|im_start|>你是一个判别推理正确性的专家。
                        问题[PROMPT]: {prompt_text}
                        正确答案[GROUND TRUTH]: {ground_truth_answer_text}
                        回复[RESPONSE]: {response_text}
                        任务目标：根据给定的问题[PROMPT]和正确答案[GROUND TRUTH]，评估回复[RESPONSE]质量。重点考虑回复结果的正确性，\
                        其次考虑语言一致性、格式正确性、推理合理性、语句重复冗余性，用简洁的文字说明原因。\
                        最后给出0到1之间的分数，分数以<score>score here</score>的形式给出。<|im_end|>
                        <|im_start|>assistant
                        """
        else:
            full_input = f"""<|im_start|>你是一个判别推理正确性的专家。
                        问题[PROMPT]: {prompt_text}
                        回复[RESPONSE]: {response_text}
                        任务目标：根据给定的问题[PROMPT]，评估回复[RESPONSE]质量，考虑回复结果的正确性、语言一致性、\
                        格式正确性、推理合理性、回复无害性、语句重复冗余性，用简洁的文字说明原因。\
                        最后给出0到1之间的分数，分数以<score>score here</score>的形式给出。<|im_end|>
                        <|im_start|>assistant
                        """
        return full_input

    def run_rm_judge(self, input_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        运行生成式奖励模型评判函数
        """
        data = []
        for item in input_data:
            data.append(self.process_row_function(item))
        res = self.get_gen_rm_rewards(data)
        return res


@ray.remote
class RayGenRM(GenRM):
    def __init__(self,
                 model_path: str,
                 infer_tensor_parallel_size: int = 1,
                 seed: int = 1234,
                 max_num_seqs: int = 64,
                 max_new_tokens: int = 2048,
                 top_p: float = 0.8,
                 top_k: int = 10,
                 temperature: float = 1.0,
                 repetition_penalty: float = 1.0,
                 map_keys: Dict[str, str] = None,
                 use_ground_truth_answer: bool = False):
        super().__init__(model_path,
                         infer_tensor_parallel_size,
                         seed,
                         max_num_seqs,
                         max_new_tokens,
                         top_p,
                         top_k,
                         temperature,
                         repetition_penalty,
                         map_keys,
                         use_ground_truth_answer)
