# 性能调优

## 概述

性能调优模块为强化学习训练流程提供了性能数据采集、分析能力。

## 配置选项

profiler 通过 YAML 配置文件中的 `profiler_config` 部分进行配置：

```yaml
profiler_config:
  integrated:                                # 选择性能调优的worker, 当前支持添加integrated(查看integrated_worker性能数据)、trainer(查看RayGRPOTrainer.fit执行流程)
    profile: false                           # 启用/关闭性能分析，所有性能数据采集均依赖该开关开启
    mstx: false                              # 启用/关闭轻量级打点采集模式
    stage: all                               # 性能数据采集的阶段（integrated和actor可选）
    profile_save_path: ./profiler_data       # 性能数据输出目录
    profile_export_type: text                # 导出格式："text" 或 "db"（db 可减少约 70% 的磁盘空间使用）
    profile_step_start: 0                    # 指定开启采集数据的步骤
    profile_step_end: 1                      # 指定结束采集数据的步骤，实际采集步数为 profile_step_end-profile_step_start，不包含end
    profile_level: level1                    # 性能数据采集级别："level_none"，"level0", "level1", "level2"
    profile_with_memory: false               # 启用/关闭内存分析
    profile_record_shapes: false             # 是否记录张量形状
    profile_with_cpu: true                   # 是否包含"Host侧"性能数据
    profile_with_npu: true                   # 是否包含"device侧（NPU)"性能数据
    profile_with_module: false               # 是否包含Python侧调用栈信息
    profile_analysis: false                  # 是否在采集后自动解析数据
    profile_ranks: all                       # 指定采集数据的卡号，默认为all，表示采集所有rank的profiling数据，可以设置列表指定全局卡号，如需采集rank 0和rank 1可设置[0, 1]
```

## 性能数据采集

GRPO算法涉及多个worker模块交互，包含训练、推理等流程。在完整训练过程中，性能数据量可能较大，以下是几种优化分析效率的方法：

1. **减小训练参数规模**：
   - 关键配置：减少单条response最大生成token数量`sampling_config.max_tokens <= 64`，降低全局批次大小：`megatron_training.global_batch_size <= 8`
   - 适用场景：调试内存问题或与批次大小/序列长度无关的性能问题

2. **使用轻量级采集模式**：
   - 关键配置：`profile=true`、`mstx=true`、`profile_level=level_none`、`profile_with_cpu=false`、`profile_with_npu=true`
   - 适用场景：轻量级采集包含自定义打点和所有通信算子的内置打点，MindSpeed-RL已集成所有worker的关键计算函数、dispatch_transfer_dock_data、resharding等关键函数的自定义打点。如需查看某代码片段在timeline中的执行耗时，可通过以下两种方式在MindSpeed-RL中添加自定义打点：
   ```python
   # 方式一，使用装饰器装饰函数
   from mindspeed_rl.utils.utils import mstx_timer_decorator
   
   @mstx_timer_decorator
   def your_function():
       # 函数代码
       pass
   
   # 方式二，框住代码片段
   import torch_npu

   id = torch_npu.npu.mstx.range_start("your_tag_name")
   result = complex_operation()  # 需要记录打点时间片的代码
   torch_npu.npu.mstx.range_end(id)
   ```
   轻量级采集数据量较小，无需调整训练参数，适用于检查模块执行时间是否异常以及多机间的通信瓶颈。

3. **按训练阶段分段采集**：
   - 关键配置：integrated_worker涉及多个计算过程，我们可以指定某一个计算阶段采集profiling数据。对于integrated_worker，`stage`参数可选择设置actor_generate、actor_compute_log_prob、reference_compute_log_prob、actor_update来采集对应阶段数据。所设置的采集阶段在每个profiler step均会生成一份性能数据。采集数据时建议降低全局批次大小`megatron_training.global_batch_size <= 4`。
   - 适用场景：需要查看训练某一特定阶段的详细计算、通信profiling数据。

## 性能数据解析

性能数据采集后需要进行解析才能查看，可通过两种方式：

1. **离线解析**（推荐大规模集群使用）：
   ```python
   # 在性能数据采集完成后，可对所有性能数据执行离线解析（"./profiler_data"可包含多份性能数据，解析可并行进行）
   import torch_npu
   torch_npu.profiler.profiler.analyse(profiler_path="./profiler_data")
   ```

2. **在线解析**：设置`profile_analysis=true`在采集后自动解析，当性能数据量较大时，解析时间可能较长。

## 结果可视化

解析后的性能数据保存在`profile_save_path`指定目录中，可通过以下工具进行可视化：

- **MindStudio Insight**：提供丰富的性能分析视图，包括时间线视图、算子分析、通信分析。详细使用指南可参考[MindStudio文档](https://www.hiascend.com/document/detail/zh/mindstudio/700/GUI_baseddevelopmenttool/instg/instg_000002.html)

## 最佳实践

- 从轻量级分析（mstx 模式）开始识别训练的瓶颈模块
- 使用特定阶段分析聚焦于问题区域
- 仅在调试内存问题时启用内存分析
- 分析特定rank而非所有rank，以减少数据量


**注意：请更新至最新8.0.RC3 CANN包后使用level_none及export-type功能**
