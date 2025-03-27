# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
 
import time
 
import ray
import hydra
 
from mindspeed_rl.config_cls.eval_config import EvalConfig
from mindspeed_rl.evaluation.eval_impl.mmlu_eval import MmluEval
from mindspeed_rl.utils.loggers import Loggers


logger = Loggers("test evaluation")
 
 
@hydra.main(config_path='./', config_name='eval_qwen2_5_1point5b', version_base=None)
def main(config):
    ray.init()
 
    eval_config = EvalConfig(config.get("eval_config"))
 
    if 'mmlu' in eval_config.task:
        a = time.time()
 
        data_path = None
        answer = None
        score_df = None
        for path in eval_config.task_data_path:
            if 'mmlu' in path:
                data_path = path
        try:
            if data_path:
                mmlu_eval = MmluEval(test_dir=data_path, eval_args=eval_config)
                answer, score_df = mmlu_eval.eval()
                logger.info('\n{}'.format(score_df))
        except Exception as e:
            logger.info(e)
 
        logger.info(f'MMLU Running Time:, {time.time() - a}')
 
 
if __name__ == "__main__":
    main()
