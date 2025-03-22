#!/bin/bash
 
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HYDRA_FULL_ERROR=1
export PYTHONPATH="$Project_Path:$PYTHONPATH"
export PYTHONPATH=/home/ma-user/work/l30005290/deepseek-r1/code/MindSpeed-LLM/:$PYTHONPATH
export PYTHONPATH=/home/ma-user/work/l30005290/deepseek-r1/code/Megatron-LM/:$PYTHONPATH
echo $PYTHONPATH
export HCCL_DETERMINISTIC=TRUE
export HCCL_CONNECT_TIMEOUT=7200  
export HCCL_EXEC_TIMEOUT=7200
export GLOO_SOCKET_IFNAME=eth0 
export TP_SOCKET_IFNAME=eth0 
export HCCL_SOCKET_IFNAME=eth0 
 
export HCCL_ASYNC_ERROR_HANDLING=0 
export WITHOUT_JIT_COMPILE=1
export HCCL_OP_BASE_FFTS_MODE_ENABLE=FALSE 
export COMBINED_ENABLE=1         
export HCCL_IF_BASE_PORT=64321  
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
 
 
MASTER_HOST="$VC_WORKER_HOSTS"
MASTER_ADDR="${VC_WORKER_HOSTS%%,*}"
MASTER_PORT="6060"
NNODES="$MA_NUM_HOSTS"
NODE_RANK="$VC_TASK_INDEX"
NPUS_PER_NODE="$MA_NUM_GPUS"
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))
 
 
DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"
 
torchrun $DISTRIBUTED_ARGS cli/train_sft.py \
    --config-name sft_pack_qwen25_32b \
    | tee /cache/sft_pack_qwen25_32b_RL_use_deter_comp_16die.log