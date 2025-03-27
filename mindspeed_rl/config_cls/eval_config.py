# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
 
from mindspeed_rl.config_cls.base_config import BaseConfig
 
 
class EvalConfig(BaseConfig):
    """Eval configuration class."""
 
    def __init__(self, config_dict):
        """
        Initialize model configuration from the provided config dictionary.
        All instance attributes are initialized using the dictionary keys.
 
        :param config_dict: Dictionary containing the configuration parameters

        model_path: Path or the evaluation model. Default is "/path/model".
        task_data_path: Path of the evaluation test dataset. Default is "/path/eval/data".
        task: The specific evaluation task name. Default is "mmlu".
        num_vllm_instances: The number of running vLLM instances. Default is 1.
        evaluation_batch_size: The batch size of running evaluation task. Default is 1.
        instruction_template: The template of evaluation task. Default is "".
        eval_language: The language of evalution task, it will relate to template register. Default is "en".

        max_eval_samples: Max sample each dataset.
        alternative_prompt: enable another alternative prompt to evaluate. Default is None.
        origin_postprocess: use original method to get the answer. Default is None.
        prompt_type: Which template to use for constructing prompts

        max_new_tokens: Length of the output generated text.
        infer_tensor_parallel_size: Tensor parallel size during evaluation. Default is 1.
        max_num_seqs: Maximum number of sequences to process simultaneously of vLLM definition. Default is 256.
        
        temperature: Controls the randomness of predictions by scaling the logits before applying softmax. Default is 0.5.
        top_p: The cumulative probability threshold for nucleus sampling. Default is 0.9.
        top_k: The number of highest - probability tokens to consider for sampling. Default is 5.  
        repetition_penalty: Control the ratio of repeat content, it will penalize repeating generation. Default is 1 represents no penalty.
        """
        # Default values can still be defined if no config is provided
        self.model_path = "/path/model"
        self.task_data_path = "/path/eval/data"
        self.task = "mmlu"
        self.num_vllm_instances = 1
        self.evaluation_batch_size = 1
        self.instruction_template = ""
        self.eval_language = "en"
        self.max_eval_samples = None
        self.alternative_prompt = False
        self.origin_postprocess = False
        self.prompt_type = None
 
        # vllm
        self.max_new_tokens = 1
        self.infer_tensor_parallel_size = 1
        self.max_num_seqs = 256
        self.seed = 1234
        self.temperature = 0.5
        self.top_p = 0.9
        self.top_k = 5
        self.repetition_penalty = 1.0
 
        self.update(config_dict)