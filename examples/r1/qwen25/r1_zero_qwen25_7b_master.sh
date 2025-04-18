
DEFAULT_YAML="grpo_trainer_qwen25_7b.yaml"
YAML=${1:-$DEFAULT_YAML}
echo "Use $YAML"

ulimit -n 32768
mkdir logs

# 共使用多少节点训练
NNODES=2
# 每个节点有多少张卡
NPUS_PER_NODE=8
# 获取节点ip地址
LOCAL_IP=$(ifconfig | grep inet | grep -v inet6 | grep -v 'inet 127.' | grep -v '172.' | grep -v 'inet 192.168' | head -n 1 | awk '{print $2}')

# 主节点启动
ray start --head --port 6344 --dashboard-host=0.0.0.0 --dashboard-port=8260 --resources='{"NPU": '$NPUS_PER_NODE', "ip_${LOCAL_IP}": 1024}'

while true; do
    ray_status_output=$(ray status)
    npu_count=$(echo "$ray_status_output" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1)
    npu_count_int=$(echo "$npu_count" | awk '{print int($1)}')
    device_count=$((npu_count_int / $NPUS_PER_NODE))

    # 判断 device_count 是否与 NNODES 相等
    if [ "$device_count" -eq "$NNODES" ]; then
        echo "Ray cluster is ready with $device_count devices (from $npu_count NPU resources), starting Python script."
        ray status
        python cli/train_grpo.py --config-name $YAML 2>&1 | tee logs/training.log
        break
    else
        echo "Waiting for Ray to allocate $NNODES devices. Current device count: $device_count"
        sleep 5
    fi
done
