# pkill -9 python
ray stop --force
export RAY_DEDUP_LOGS=0
export HYDRA_FULL_ERROR=1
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

python $PROJECT_PATH/cli/train_grpo.py --config-dir="$PROJECT_PATH"/tests/st/configs --config-name=test_grpo_trainer_qwen25_7b_ref_split \
    actor_config.tensor_model_parallel_size=2 \
    actor_config.pipeline_model_parallel_size=2 \
    actor_config.load=/workspace/weight/Qwen2.5-7B-Instruct-tp2pp2 \
    ref_config.tensor_model_parallel_size=2 \
    ref_config.pipeline_model_parallel_size=2 \
    ref_config.load=/workspace/weight/Qwen2.5-7B-Instruct-tp2pp2 \
    megatron_training.tokenizer_name_or_path=/workspace/weight/Qwen2.5-7B-Instruct \
    rl_config.actor_resource.num_npus=4 \
    rl_config.reference_resource.num_npus=4 \
    megatron_training.train_iters=500 \
    rl_config.ref_save=/workspace/weight/ref_save \
    actor_config.save=/workspace/weight/actor_save \
    megatron_training.save_interval=100 \
    rl_config.ref_model_sync_steps=100 \
    2>&1 | tee $PROJECT_PATH/logs/test_update_ref_full.log
