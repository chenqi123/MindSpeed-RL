# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
 
import os
import sys
from pathlib import Path
import time
from typing import Dict
 
import ray
import hydra
 
sys.path.append(str(Path(__file__).parents[2]))
 
from mindspeed_rl.config_cls.eval_config import EvalConfig
from mindspeed_rl.evaluation.eval_impl.mmlu_eval import MmluEval
from mindspeed_rl.utils.loggers import Loggers


logger = Loggers(__name__)

 
def parse_eval_config(config: Dict):
    eval_config = EvalConfig(config.get("eval_config"))
    return eval_config
 
 
def mmlu(eval_args):
    data_path = None
    answer = None
    score_df = None
    for path in eval_args.task_data_path:
        if 'mmlu' in path:
            data_path = path
    try:
        if data_path:
            mmlu_eval = MmluEval(test_dir=data_path, eval_args=eval_args)
            answer, score_df = mmlu_eval.eval()
            logger.info('\n{}'.format(score_df))
    except Exception as e:
        logger.info(e)
 
    return answer, score_df
 
 
@hydra.main(config_path='../configs/yaml', config_name='eval_qwen2_5_7B', version_base=None)
def main(config):
 
    ray.init()
 
    eval_config = parse_eval_config(config)
 
    if 'mmlu' in eval_config.task:
        a = time.time()
        mmlu(eval_config)
        logger.info(f'MMLU Running Time:, {time.time() - a}')
 
 
if __name__ == '__main__':
    main()
