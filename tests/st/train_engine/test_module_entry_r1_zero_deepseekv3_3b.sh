#!/bin/bash
set -e
ulimit -n 32768
ray start --head --port 6344 --dashboard-host=0.0.0.0 --dashboard-port=8260 --resources='{"NPU": 8}'
ray status

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$SCRIPT_DIR/../../..:$PYTHONPATH
PROJECT_PATH=$SCRIPT_DIR/../../..

python cli/train_grpo.py --config-dir="$PROJECT_PATH"/tests/st/configs --config-name=test_r1_zero_deepseekv3_3b
# 删除训练保存的权重
rm -rf /tmp/st/r1_zero_deepseekv3
# 关闭之前打开的ray
ray stop
