#!/bin/bash

# 获取脚本的绝对路径
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$SCRIPT_DIR/../../..:$PYTHONPATH
GPUS_PER_NODE=8
 
ray stop

 
python $SCRIPT_DIR/test_evaluation.py --config-name eval_qwen2_5_1point5B

ray stop
