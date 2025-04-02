#!/bin/bash

export CUDA_DEVICE_MAX_CONNECTIONS=1
# 获取脚本的绝对路径
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$SCRIPT_DIR/../../..:$PYTHONPATH

GPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=6001
NNODES=1
NODE_RANK=0

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

HF_ARGS="
    --tokenizer-name-or-path /data/for_dt/weights/DeepSeek-V3-Fake \
    --load-format auto \
    --load /data/for_dt/weights/DeepSeek-V3-Fake \
    --tensor-parallel-size 8 \
    --task chat \
"

torchrun $DISTRIBUTED_ARGS $SCRIPT_DIR/../../../cli/infer_vllm.py \
    $HF_ARGS \
    --query "Write an essay about the importance of higher education." \
    --distributed-backend nccl

MG_ARGS="
    --tokenizer-name-or-path /data/for_dt/weights/DeepSeek-V3-Fake \
    --load-format auto \
    --load /data/for_dt/weights/DeepSeek-V3-Fake-tp8pp1ep1 \
    --tensor-parallel-size 8 \
    --task chat \
"

torchrun $DISTRIBUTED_ARGS $SCRIPT_DIR/../../../cli/infer_vllm.py \
    $MG_ARGS \
    --query "Write an essay about the importance of higher education." \
    --distributed-backend nccl
