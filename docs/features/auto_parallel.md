# 多任务自动并行

## 背景介绍

在RL对齐训练中包含多种不同的计算任务，如Generation、Reference forward、Actor forward、Actor update，每个计算任务可以使用不同的并行配置，在分离模式下每个计算任务还会占用不同的计算卡数。由此导致多任务并行配置调优的搜索空间极大，加大了人工调优的难度。因此，需要构建多任务自动并行系统根据资源数目、模型结构、全共卡/分离模式给用户自动推荐一个理论性能最优的资源分配策略和多任务并行配置。

## 方案介绍

多任务自动并行整体方案如下图所示，输入包括集群信息、模型结构、全共卡/分离模式。全共卡模式下默认每个任务都占有全部的卡数，仅搜索并行配置；分离模式下同时搜索每个任务的最佳资源分配策略以及该资源分配策略下的最优并行配置。

![1](../../sources/images/auto_parallel/auto_parallel.png)

下图展示了多任务自动并行的UML类图。各模块作用如下：

* GeneraionCostModel、ActorCostModel、ReferenceCostModel：分别负责对Generation、Actor_update、Reference_fwd在不同的并行配置下的E2E耗时进行建模
* GenerationSearchSpace、RefSearchSpace、ActorSearchSpace：分别负责构建Generation、Reference_fwd、Actor_update在指定的资源分配策略下的搜索空间
* IntegratedSearch：实现了全共卡模式下的完整搜索流程，调用xxxSearchSpace类完成单任务搜索空间的构建，调用xxxCostModel类完成单任务E2E耗时的建模，然后搜索得到各任务的最优并行配置返回

![2](../../sources/images/auto_parallel/auto_parallel_UML.png)

## 使用介绍

在启动训练的yaml配置文件的**rl_config字段下面添加auto_parallel配置**：

```yaml
auto_parallel:
  enabled: true
  mode: 'integrated'
  world_size: 16
  work_dir: ./autoparallel_cache
```

如果涉及多机搜索，需要通过环境变量配置多个节点的信息。需要配置的环境变量如下：

| 环境变量 | 作用 |
| -------- | ---- |
|  CURRENT_ADDR    |  当前节点的IP地址    |
| MASTER_ADDR | 主节点的IP地址 |
| NNODES | 节点数 |
| NPUS_PER_NODE | 每个节点上的NPU数量 |
| NODE_RANK | 节点的rank id |

**然后在所有的节点上直接通过python启动搜索，无需手动拉起ray服务：**

```shell
python cli/train_grpo.py --config-name grpo_qwen25_32b_A2.yaml
```

## 测试结果

| 模型    | 集群规模 | 默认并行配置                                                 | 搜索并行配置                                                 | 端到端性能对比                                    |
| ------- | -------- | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------- |
| Qwen32B | 1xA3     | Generate: pp1-tp2-mbs64<br />Actor: pp2-tp8-mbs2<br />Ref: pp2-tp8-mbs32 | Generate: pp1-tp2-mbs64<br />Actor: pp4-tp4-层分布16,17,16,15-mbs1<br />Ref: pp4-tp4-层分布16,17,16,15-mbs4 | 搜索出来的并行配置相较于默认并行配置性能提升15TPS |

