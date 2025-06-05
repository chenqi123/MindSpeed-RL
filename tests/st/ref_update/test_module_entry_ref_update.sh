#!/bin/bash
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HCCL_DETERMINISTIC=True


SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$SCRIPT_DIR/../:$PYTHONPATH
PROJECT_PATH=$SCRIPT_DIR/../../..
PROFILER_DATA_PATH=$PROJECT_PATH/ci/profiler_data
rm -rf $PROFILER_DATA_PATH

mkdir -p $PROJECT_PATH/logs

export GLOO_SOCKET_IFNAME=enp189s0f0
export RAY_DEBUG_POST_MORTEM=1

case1=on
case2=on
case3=on


if [[ $case1 == on ]];then
#* Actor dp2, Ref dp2, 8卡同步

python $SCRIPT_DIR/test_ref_update.py --config-dir="$PROJECT_PATH"/tests/st/configs --config-name=test_grpo_trainer_qwen25_7b_ref_split \
    actor_config.tensor_model_parallel_size=2 \
    actor_config.pipeline_model_parallel_size=1 \
    actor_config.load=/workspace/weight/Qwen2.5-7B-Instruct-tp2pp1 \
    ref_config.tensor_model_parallel_size=2 \
    ref_config.pipeline_model_parallel_size=1 \
    ref_config.load=/workspace/weight/Qwen2.5-7B-Instruct-tp2pp1 \
    megatron_training.tokenizer_name_or_path=/workspace/weight/Qwen2.5-7B-Instruct \
    rl_config.actor_resource.num_npus=4 \
    rl_config.reference_resource.num_npus=4 \
    2>&1 | tee $PROJECT_PATH/logs/test_ref_update_case1.log
fi


if [[ $case2 == on ]];then
#* Actor dp1, Ref dp1, 8卡同步

python $SCRIPT_DIR/test_ref_update.py --config-dir="$PROJECT_PATH"/tests/st/configs --config-name=test_grpo_trainer_qwen25_7b_ref_split \
    actor_config.tensor_model_parallel_size=2 \
    actor_config.pipeline_model_parallel_size=2 \
    actor_config.load=/workspace/weight/Qwen2.5-7B-Instruct-tp2pp2 \
    ref_config.tensor_model_parallel_size=2 \
    ref_config.pipeline_model_parallel_size=2 \
    ref_config.load=/workspace/weight/Qwen2.5-7B-Instruct-tp2pp2 \
    megatron_training.tokenizer_name_or_path=/workspace/weight/Qwen2.5-7B-Instruct \
    rl_config.actor_resource.num_npus=4 \
    rl_config.reference_resource.num_npus=4 \
    2>&1 | tee $PROJECT_PATH/logs/test_ref_update_case2.log
fi


if [[ $case3 == on ]];then
#* Actor dp1, Ref dp1, 4卡同步

python $SCRIPT_DIR/test_ref_update.py --config-dir="$PROJECT_PATH"/tests/st/configs --config-name=test_grpo_trainer_qwen25_7b_ref_split \
    actor_config.tensor_model_parallel_size=2 \
    actor_config.pipeline_model_parallel_size=1 \
    actor_config.load=/workspace/weight/Qwen2.5-7B-Instruct-tp2pp1 \
    ref_config.tensor_model_parallel_size=2 \
    ref_config.pipeline_model_parallel_size=1 \
    ref_config.load=/workspace/weight/Qwen2.5-7B-Instruct-tp2pp1 \
    megatron_training.tokenizer_name_or_path=/workspace/weight/Qwen2.5-7B-Instruct \
    rl_config.actor_resource.num_npus=2 \
    rl_config.reference_resource.num_npus=2 \
    2>&1 | tee $PROJECT_PATH/logs/test_ref_update_case3.log
fi