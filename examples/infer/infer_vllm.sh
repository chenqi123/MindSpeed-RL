#!/bin/bash

export CUDA_DEVICE_MAX_CONNECTIONS=1
export GLOO_SOCKET_IFNAME="Your SOCKET IFNAME"
export TP_SOCKET_IFNAME="Your SOCKET IFNAME"

GPUS_PER_NODE=1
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

INFER_ARGS="
    --tokenizer-name-or-path '' \
    --load-format megatron \
    --load '' \
    --tensor-parallel-size 1 \
"

torchrun $DISTRIBUTED_ARGS cli/infer_vllm.py \
    $INFER_ARGS \
    --distributed-backend nccl
