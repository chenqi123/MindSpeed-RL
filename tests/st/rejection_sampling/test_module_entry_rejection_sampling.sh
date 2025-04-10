#!/bin/bash

# 获取脚本的绝对路径
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$SCRIPT_DIR/../../..:$PYTHONPATH

ray stop

python $SCRIPT_DIR/test_rj.py --config-name rj_qwen25_7b.yaml