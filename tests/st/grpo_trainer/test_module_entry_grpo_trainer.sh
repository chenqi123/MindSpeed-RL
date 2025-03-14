#!/bin/bash

export CUDA_DEVICE_MAX_CONNECTIONS=1
export HYDRA_FULL_ERROR=1

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$SCRIPT_DIR/../../..:$PYTHONPATH

echo "start test_grpo_trainer st"

python "${SCRIPT_DIR}"/test_grpo_trainer.py