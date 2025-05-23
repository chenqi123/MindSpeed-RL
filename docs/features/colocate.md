# MindSpeed-RL worker 共置方案

## 注意事项

共置功能走**单卡多进程 HCCL 通信**，在**25.RC1及更新版本**的 CANN、HDK 上支持该功能，其以下的版本不能使用 *colocate_actor_and_ref* 参数.

## 参数配置

**在训练yaml文件的rl_config字段中添加：**

```bash
# 开启 actor 与 ref 共置
colocate_actor_and_ref: true

# 分别指定 actor 与 ref 的卡数
actor_resource:
    num_npus: 16
ref_resource:
    num_npus: 4
```

**此时可以独立配置 actor_config 与 ref_config：**
```bash
actor_config:
    tensor_model_parallel_size: 4
    pipeline_model_parallel_size: 4

ref_config:
    tensor_model_parallel_size: 4
    pipeline_model_paralell_size: 1
```

在 **configs/envs/runtime_env.yaml** 下配置以下环境变量：
```bash
HCCL_HOST_SOCKET_PORT_RANGE: "60000-60050"
HCCL_NPU_SOCKET_PORT_RANGE: "61000-61050"
```
