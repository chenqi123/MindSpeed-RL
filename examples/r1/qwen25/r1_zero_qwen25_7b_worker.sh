ulimit -n 32768
mkdir logs

NNODES=2
NPUS_PER_NODE=8
MASTER_ADDR="主节点 IP 地址"

# 获取节点ip地址
LOCAL_IP=$(ifconfig | grep inet | grep -v inet6 | grep -v 'inet 127.' | grep -v '172.' | grep -v 'inet 192.168' | head -n 1 | awk '{print $2}')

# 子节点尝试往主节点注册ray直到成功
while true; do
    # 尝试连接 Ray 集群
    ray start --address="$MASTER_ADDR:6344" --resources='{"NPU": '$NPUS_PER_NODE', "ip_${LOCAL_IP}": 1024}'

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
