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

export GLOO_SOCKET_IFNAME=ens3f0
export TP_SOCKET_IFNAME=ens3f0
export HCCL_SOCKET_IFNAME=ens3f0

export HCCL_INTRA_ROCE_ENABLE=1
# export RAY_DEBUG_POST_MORTEM=1
export TASK_QUEUE_ENABLE=2
export HCCL_IF_BASE_PORT=24703

tp=4
pp=2
load_ckpt=/workspace/weight/Qwen2.5-32B-Instruct-tp4pp2

YAML=test_grpo_trainer_qwen25_32b_ref_split

NNODES=2
NPUS_PER_NODE=16
#修改为对应主节点IP
MASTER_ADDR="141.61.41.163"
#获取当前机器IP
CURRENT_IP=$(ip -4 addr show $(ip -o -4 route show to default | awk '{print $5}') | grep -oP '(?<=inet\s)\d+(\.\d+){3}')
echo "CURRENT_IP: $CURRENT_IP"

if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
  # 主节点启动
  ray start --head --port 6766 --dashboard-host=$MASTER_ADDR --node-ip-address=$CURRENT_IP --dashboard-port=8260 --resources='{"NPU": '$NPUS_PER_NODE'}'

  while true; do
      ray_status_output=$(ray status)
      npu_count=$(echo "$ray_status_output" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1)
      npu_count_int=$(echo "$npu_count" | awk '{print int($1)}')
      device_count=$((npu_count_int / $NPUS_PER_NODE))

      # 判断 device_count 是否与 NNODES 相等
      if [ "$device_count" -eq "$NNODES" ]; then
          echo "Ray cluster is ready with $device_count devices (from $npu_count NPU resources), starting Python script."
          ray status

        python $PROJECT_PATH/cli/train_grpo.py --config-dir="$PROJECT_PATH"/tests/st/configs --config-name=$YAML \
            megatron_training.model=qwen25_32b \
            actor_config.tensor_model_parallel_size=$tp \
            actor_config.pipeline_model_parallel_size=$pp \
            actor_config.load=$load_ckpt \
            ref_config.tensor_model_parallel_size=$tp \
            ref_config.pipeline_model_parallel_size=$pp \
            ref_config.load=$load_ckpt \
            ref_config.model=qwen25_32b \
            ref_config.micro_batch_size=2 \
            megatron_training.tokenizer_name_or_path=/workspace/weight/Qwen2.5-32B-Instruct \
            megatron_training.global_batch_size=32 \
            megatron_training.no_shuffle=true \
            megatron_training.full_shuffle_instruction_dataset=false \
            megatron_training.seed=1234 \
            actor_config.model=qwen25_32b \
            actor_config.micro_batch_size=2 \
            rl_config.actor_resource.num_npus=16 \
            rl_config.reference_resource.num_npus=16 \
            rl_config.mini_batch_size=32 \
            megatron_training.train_iters=500 \
            rl_config.ref_save=/workspace/weight/ref_save \
            actor_config.save=/workspace/weight/actor_save \
            megatron_training.save_interval=20 \
            rl_config.ref_model_sync_steps=1 \
            megatron_training.global_batch_size=32 \
            generate_config.infer_tensor_parallel_size=8 \
            generate_config.max_num_seqs=1024 \
            2>&1 | tee $PROJECT_PATH/logs/test_Qwen32B_32p_update_ref_full.log

          break
      else
          echo "Waiting for Ray to allocate $NNODES devices. Current device count: $device_count"
          sleep 5
      fi
  done
else
  # 子节点尝试往主节点注册ray直到成功
  while true; do
      # 尝试连接 Ray 集群
      ray start --address="$MASTER_ADDR:6766" --resources='{"NPU": '$NPUS_PER_NODE'}' --node-ip-address=$CURRENT_IP

      # 检查连接是否成功
      ray status
      if [ $? -eq 0 ]; then
          echo "Successfully connected to the Ray cluster!"
          break
      else
          echo "Failed to connect to the Ray cluster. Retrying in 5 seconds..."
          sleep 5
      fi
  done
fi