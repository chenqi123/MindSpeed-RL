#!/bin/bash
export HCCL_CONNECT_TIMEOUT=7200    
export HCCL_EXEC_TIMEOUT=7200
 
export HCCL_ASYNC_ERROR_HANDLING=0
export WITHOUT_JIT_COMPILE=1
export HCCL_OP_BASE_FFTS_MODE_ENABLE=FALSE   
export COMBINED_ENABLE=1           
export HCCL_IF_BASE_PORT=64321   
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
 

if [[ -n "$VC_WORKER_HOSTS" ]]; then
    MASTER_HOST="$VC_WORKER_HOSTS"
    MASTER_ADDR="${VC_WORKER_HOSTS%%,*}"
    MASTER_PORT="6060"
    NNODES="$MA_NUM_HOSTS"
    NODE_RANK="$VC_TASK_INDEX"
    NPUS_PER_NODE="$MA_NUM_GPUS"
    export GLOO_SOCKET_IFNAME=eth0   
    export TP_SOCKET_IFNAME=eth0   
    export HCCL_SOCKET_IFNAME=eth0 
elif [[ -n "$MA_VJ_NAME" ]]; then
    MASTER_HOST="${MA_VJ_NAME}-${MA_TASK_NAME}-0.${MA_VJ_NAME}:6060"
    MASTER_ADDR="${MASTER_HOST%%:*}"
    MASTER_PORT="${MASTER_HOST##*:}"
    NNODES="$MA_NUM_HOSTS"
    NODE_RANK="$VC_TASK_INDEX"
    NPUS_PER_NODE=${NPUS_PER_NODE:=8}
    WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))
    export GLOO_SOCKET_IFNAME=eth0   
    export TP_SOCKET_IFNAME=eth0    
    export HCCL_SOCKET_IFNAME=eth0  
elif [[ -n "$VC_MAIN_HOSTS" ]]; then

    RANKTABLE_RESULT=$(python $SHELL_FOLDER/../tools/get_rank_table.py)
    IFS=',' read -r NNODES NODE_RANK NPUS_PER_NODE <<< "$RANKTABLE_RESULT"
    MASTER_ADDR="$VC_MAIN_HOSTS"
    MASTER_PORT=6060
    NNODES="$NNODES"
    NODE_RANK="$NODE_RANK"
    NPUS_PER_NODE="$NPUS_PER_NODE"
    WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))
    export GLOO_SOCKET_IFNAME=enp67s0f5   
    export TP_SOCKET_IFNAME=enp67s0f5     
    export HCCL_SOCKET_IFNAME=enp67s0f5  
else
    MASTER_ADDR="10.170.22.183"
    MASTER_PORT=6060
    NNODES="$MA_NUM_HOSTS"
    NODE_RANK=$RANK_AFTER_ACC
    NPUS_PER_NODE=${NPUS_PER_NODE:=8}
    WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))
    export GLOO_SOCKET_IFNAME=enp67s0f5   
    export TP_SOCKET_IFNAME=enp67s0f5     
    export HCCL_SOCKET_IFNAME=enp67s0f5  
fi
 
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HCCL_DETERMINISTIC=True
 
Project_Path=$(dirname $(dirname $(dirname $(readlink -f "$0"))))
export PYTHONPATH="$Project_Path:$PYTHONPATH"
echo $PYTHONPATH
 
DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"
export HYDRA_FULL_ERROR=1
 
torchrun $DISTRIBUTED_ARGS cli/train_rm.py \
    --config-name orm_trainer_qwen25_32b \
    | tee /cache/train_orm_qwen25_32b_RL.log