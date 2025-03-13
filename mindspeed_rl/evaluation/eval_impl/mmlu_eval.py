# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
 
import os
import json
import re
import pandas as pd
 
import ray
import torch
import torch_npu
 
from mindspeed_rl.evaluation.eval_impl.template import MMLU_TEMPLATE_DIR, get_eval_template
from mindspeed_rl.evaluation.eval_utils.mmlu_utils import _format_example, postprocess
from mindspeed_rl.evaluation.eval_impl.vllm_infer import RayInferActor
from mindspeed_rl.utils.loggers import Loggers


logger = Loggers(__name__)
 
 
class MmluEval:
    def __init__(self, test_dir, eval_args,
                 instruction_template="{few_shot_examples}\n\n"
                                      "{question}\nAnswer:",
                 output_template1=r".*(?P<answer>[A|B|C|D])\..*",
                 output_template2=r"(?P<answer>[A|B|C|D])"):
        self.test_dir = test_dir
        self.instruction_template = instruction_template
        self.output_template = [output_template1, output_template2]
        self.batch_size = eval_args.evaluation_batch_size
        self.file_pbar = None
        self.task_pbar = None
        self.eval_template = None
        self.prompt_type = None
        if eval_args.prompt_type is not None:
            self.prompt_type = eval_args.prompt_type.strip()
            self.eval_template = get_eval_template(eval_args.eval_language)
        self.max_eval_samples = eval_args.max_eval_samples
        self.eval_args = eval_args
        self.num_vllm_instances = eval_args.num_vllm_instances
 
        # init vllm engine
        self.vllm_eval = [
            RayInferActor.options(resources={"NPU": eval_args.infer_tensor_parallel_size}).remote(self.eval_args) 
            for _ in range(self.num_vllm_instances)]
 
        for vllm_ins in self.vllm_eval:
            vllm_ins.init_vLLM.remote()
 
    def eval(self) -> (dict, pd.DataFrame):
        answer_result = {}
        score_datas = []
        total_acc_n = 0
        total_n = 0
        with open(MMLU_TEMPLATE_DIR, encoding='utf-8') as f:
            mmlu_few_shot_template = json.load(f)
 
        for file in os.listdir(self.test_dir):
            file_path = os.path.join(self.test_dir, file)
 
            if os.path.exists(file_path):
                data_df = pd.read_csv(file_path, names=['question', 'A', 'B', 'C', 'D', 'answer'])
            else:
                raise FileNotFoundError(f"Error: {file_path} does not exist.")
 
            subject_name = re.sub(r'(?:_test|_val|_dev)?\.\w+$', "", file)  # 文件命名规则类似  {subject}_test.csv
            subject = subject_name.replace("_", " ")
            subject_result = {}
            acc_n = 0
            instructions = []
            corrects = []
 
            if self.max_eval_samples is not None:
                origin_len = len(data_df)
                data_df = (
                    data_df[0:min(self.max_eval_samples, origin_len)]
                )
 
                logger.info("%s length from %s to %s !!!", subject_name, str(origin_len), str(len(data_df)))
 
            if subject_name not in mmlu_few_shot_template:
                logger.error(f"missing '{subject_name}' instruction_template in {MMLU_TEMPLATE_DIR}")
                if self.file_pbar is not None:
                    self.file_pbar.update()
                continue
 
            idx = 0
            for _, row in data_df.iterrows():
                instruction = None
                if self.prompt_type is not None or self.eval_args.alternative_prompt:
                    train_dir = os.path.join(os.path.dirname(self.test_dir), "dev")
                    train_file_path = os.path.join(train_dir, subject_name + "_dev.csv")
 
                    if not os.path.exists(train_file_path):
                        raise FileExistsError("The file ({}) does not exist !".format(train_file_path))
 
                    train_data_df = pd.read_csv(train_file_path, names=['question', 'A', 'B', 'C', 'D', 'answer'])
                    support_set = (
                        train_data_df.sample(min(5, len(train_data_df)), random_state=self.eval_args.seed)
                    )
 
                    if not self.eval_args.alternative_prompt:
                        instruction = self.eval_template.format_example(
                            target_data=row,
                            support_set=support_set,
                            subject_name=subject_name,
                        )
                    else:
                        instruction = _format_example(
                            target_data=row,
                            support_set=train_data_df,
                            subject_name=subject_name,
                        )
                else:
                    test_question = f"{row['question']}\nA. {row['A']}\nB. {row['B']}\nC. {row['C']}\nD. {row['D']}"
                    instruction = self.instruction_template.format(
                        few_shot_examples=mmlu_few_shot_template[subject_name],
                        subject=subject,
                        question=test_question)
                instructions.append(instruction)
                corrects.append(row['answer'])
                if len(instructions) == self.batch_size * self.num_vllm_instances:
                    # 调用vllm获取推理结果
                    generated_seqs = ray.get(
                        [vllm_ins.generate_sequences.remote(instructions[i * self.batch_size:(i + 1) * self.batch_size])
                         for i, vllm_ins in enumerate(self.vllm_eval)])
 
                    chat_results = [[output[0].outputs[0].text] for output in generated_seqs]
 
                    if chat_results:
                        for index, chat_result in enumerate(chat_results):
                            try:
                                answer = chat_result[
                                    0].lstrip() if not self.eval_args.alternative_prompt else postprocess(
                                    chat_result, 'ABCD', corrects[index], self.eval_args.origin_postprocess)
                                match_flag = False
                                for template_idx, template in enumerate(self.output_template):
                                    try:
                                        result = re.match(template, answer).group(
                                            'answer') if not self.eval_args.alternative_prompt else answer
                                        logger.info(
                                            f"correct: {corrects[index]}, AI: {result}")
                                        subject_result[str(idx - len(chat_results) + index + 1)] = result
                                        if subject_result[str(idx - len(chat_results) + index + 1)] == corrects[
                                            index]:
                                            acc_n += 1
                                        match_flag = True
                                        break
                                    except Exception as e:
                                        if template_idx == len(self.output_template) - 1:
                                            logger.info(e)
                                        continue
                                if not match_flag:
                                    logger.info("xx. AI answer: %s", answer)
                            except Exception as e:
                                logger.info(e)
                    instructions = []
                    corrects = []
 
                if self.task_pbar is not None:
                    self.task_pbar.update()
                idx += 1
            logger.info(f"subject name {subject_name} finished!")
            question_num = len(data_df)
            local_tensor = torch.tensor([acc_n, question_num])
            acc_n, total_questions = local_tensor.tolist()
            logger.info(
                f'{subject_name} has {acc_n} corrects in {total_questions} questions, with accuracy {acc_n / total_questions}')
            total_n += total_questions
            total_acc_n += acc_n
            answer_result[subject_name] = subject_result
            score_datas.append([subject_name, total_questions, acc_n / total_questions])
 
        logger.info(f"mmlu acc = {total_acc_n}/{total_n}={total_acc_n / total_n}")
        score_datas.append(["total", total_n, total_acc_n / total_n])
        score_df = pd.DataFrame(columns=['subject', 'question_n', 'acc'], data=score_datas)
        return answer_result, score_df
    