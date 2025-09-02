# Module Alias 特性

Module Alias 是 NPU 插件框架的一个核心特性，提供了在运行时注入模块别名和符号的能力。该特性允许您将本地模块映射到外部包的命名空间中，使得上游包能够透明地访问您的本地实现，而无需修改其源代码。

## 特性概述

Module Alias 特性解决了在集成 NPU 支持时需要提供缺失模块或替换现有模块的问题。通过这个特性，您可以：

- **透明模块替换**：将本地模块注入到外部包命名空间
- **符号重导出**：选择性地导出模块中的特定符号
- **依赖解耦**：避免修改上游包的导入语句
- **动态注入**：运行时决定模块映射关系
- **批量处理**：支持批量注入多个模块别名

## 核心组件

### 模块别名注入函数

```python
from verl_npu.core import inject_module_alias

# 注入单个模块别名
success = inject_module_alias(
    source_module_name="verl_npu.workers.custom_worker",
    target_module_name="verl.workers.custom_worker"
)
```

### 批量注入函数

```python
from verl_npu.core import inject_module_aliases_batch

# 批量注入多个模块别名
module_pairs = [
    ("verl_npu.models.npu_model", "verl.models.npu_model"),
    ("verl_npu.optimizers.npu_optimizer", "verl.optimizers.npu_optimizer"),
]
inject_module_aliases_batch(module_pairs)
```

### bootstrap函数

```python
from verl_npu.core import bootstrap_default_aliases

# 自动引导默认的模块别名
bootstrap_default_aliases()
```

## 快速开始

### 基本用法 - 单个模块别名

```python
from verl_npu.core import inject_module_alias

# 场景：上游包期望 verl.workers.npu_worker 模块存在
# 但我们的实现在 verl_npu.workers.npu_worker

# 注入模块别名
success = inject_module_alias(
    source_module_name="verl_npu.workers.npu_worker",
    target_module_name="verl.workers.npu_worker"
)

if success:
    print("Module alias injected successfully")
    
    # 现在上游包可以正常导入
    from verl.workers.npu_worker import NPUWorker  # 实际来自 verl_npu
    
    worker = NPUWorker()
    worker.start()
```

### 选择性符号导出

```python
# 只导出特定的符号，而不是整个模块
success = inject_module_alias(
    source_module_name="verl_npu.models.advanced_model",
    target_module_name="verl.models.advanced_model",
    export_symbols=["AdvancedModel", "ModelConfig", "create_model"]
)

# 现在只有指定的符号可以从别名模块导入
from verl.models.advanced_model import AdvancedModel  # ✓ 可用
from verl.models.advanced_model import ModelConfig   # ✓ 可用
# from verl.models.advanced_model import InternalHelper  # ✗ 不可用
```

### 批量模块别名注入

```python
from verl_npu.core import inject_module_aliases_batch

# 定义多个模块映射关系
module_mappings = [
    # (源模块, 目标模块)
    ("verl_npu.workers.sharding_manager.hybrid_tp_config", 
     "verl.workers.sharding_manager.hybrid_tp_config"),
    
    ("verl_npu.models.npu_models", 
     "verl.models.npu_models"),
     
    ("verl_npu.optimizers.npu_optimizers", 
     "verl.optimizers.npu_optimizers"),
     
    ("verl_npu.utils.npu_utils", 
     "verl.utils.npu_utils"),
]

# 批量注入
try:
    inject_module_aliases_batch(module_mappings)
    print("All module aliases injected successfully")
except RuntimeError as e:
    print(f"Failed to inject module aliases: {e}")
```

## 高级特性

### 1. 动态模块映射

```python
import os
from verl_npu.core import inject_module_alias

def setup_dynamic_aliases():
    """根据环境动态设置模块别名"""
    
    # 基础映射
    base_mappings = [
        ("verl_npu.core.base_worker", "verl.core.base_worker"),
    ]
    
    # 根据NPU类型选择不同的实现
    npu_type = os.environ.get("NPU_TYPE", "ascend")
    
    if npu_type == "ascend":
        mappings = base_mappings + [
            ("verl_npu.ascend.ascend_worker", "verl.workers.npu_worker"),
            ("verl_npu.ascend.ascend_model", "verl.models.npu_model"),
        ]
    elif npu_type == "kunlun":
        mappings = base_mappings + [
            ("verl_npu.kunlun.kunlun_worker", "verl.workers.npu_worker"),
            ("verl_npu.kunlun.kunlun_model", "verl.models.npu_model"),
        ]
    
    # 应用映射
    for source, target in mappings:
        inject_module_alias(source, target)

# 在插件初始化时调用
setup_dynamic_aliases()
```

### 2. 条件性模块注入

```python
def conditional_module_injection():
    """根据条件注入不同的模块"""
    
    # 检查是否启用实验性功能
    if os.environ.get("ENABLE_EXPERIMENTAL", "0") == "1":
        inject_module_alias(
            "verl_npu.experimental.advanced_features",
            "verl.features.advanced_features"
        )
    
    # 检查调试模式
    if os.environ.get("DEBUG_MODE", "0") == "1":
        inject_module_alias(
            "verl_npu.debug.debug_tools",
            "verl.debug.debug_tools"
        )
    
    # 根据性能模式选择实现
    performance_mode = os.environ.get("PERFORMANCE_MODE", "balanced")
    
    if performance_mode == "high_performance":
        inject_module_alias(
            "verl_npu.performance.high_perf_impl",
            "verl.core.implementation"
        )
    elif performance_mode == "memory_efficient":
        inject_module_alias(
            "verl_npu.memory.mem_efficient_impl", 
            "verl.core.implementation"
        )
```

### 3. 层次化模块结构

```python
def setup_hierarchical_aliases():
    """设置层次化的模块别名结构"""
    
    # 核心模块
    core_modules = [
        ("verl_npu.core.npu_context", "verl.core.npu_context"),
        ("verl_npu.core.device_manager", "verl.core.device_manager"),
        ("verl_npu.core.memory_manager", "verl.core.memory_manager"),
    ]
    
    # 模型模块
    model_modules = [
        ("verl_npu.models.transformer_npu", "verl.models.transformer_npu"),
        ("verl_npu.models.embedding_npu", "verl.models.embedding_npu"),
        ("verl_npu.models.attention_npu", "verl.models.attention_npu"),
    ]
    
    # 优化器模块
    optimizer_modules = [
        ("verl_npu.optimizers.adam_npu", "verl.optimizers.adam_npu"),
        ("verl_npu.optimizers.sgd_npu", "verl.optimizers.sgd_npu"),
    ]
    
    # 工具模块
    util_modules = [
        ("verl_npu.utils.profiler", "verl.utils.profiler"),
        ("verl_npu.utils.monitor", "verl.utils.monitor"),
    ]
    
    # 批量注入所有模块
    all_modules = core_modules + model_modules + optimizer_modules + util_modules
    inject_module_aliases_batch(all_modules)
```


## 如何进行别名替换

### 在`bootstrap_default_aliases`添加

```python
# verl_npu/module_injection.py 中的实现
def bootstrap_default_aliases():
    """引导默认的模块别名"""
    
    package_root = __name__.split('.')[0]  # 'verl_npu'
    
    # 定义所有默认的模块别名对
    module_pairs = [
        # 核心工作组件
        (f"{package_root}.workers.sharding_manager.hybrid_tp_config", 
         "verl.workers.sharding_manager.hybrid_tp_config"),
        
        # NPU特定模块
        (f"{package_root}.models.npu_models",
         "verl.models.npu_models"),
         
        # 添加更多默认映射...
    ]
    
    inject_module_aliases_batch(module_pairs)
```

### 自定义bootstrap配置

```python
def bootstrap_custom_aliases():
    """自定义的模块别名引导"""
    
    # 从配置文件读取映射关系
    import json
    
    try:
        with open("npu_module_mappings.json", "r") as f:
            config = json.load(f)
        
        module_pairs = []
        for mapping in config.get("module_mappings", []):
            module_pairs.append((mapping["source"], mapping["target"]))
        
        inject_module_aliases_batch(module_pairs)
        
    except FileNotFoundError:
        print("No custom module mapping config found, using defaults")
        bootstrap_default_aliases()
```

## 与插件系统集成

### 在`__init__`中提早初始化

```python
# verl_npu/__init__.py
from verl_npu.core import bootstrap_default_aliases

def _initialize_npu_plugin():
    """初始化NPU插件"""
    
    # 第一步：引导模块别名替换（必须最早执行）
    bootstrap_default_aliases()
    
    # 第二步：应用其他patch
    from verl_npu.plugin import apply_npu_plugin
    apply_npu_plugin()

# 模块导入时立即初始化，防止patch模块加载的时候冲突
_initialize_npu_plugin()
```

## 最佳实践

### 1. 命名约定

```python
# 保持一致的命名模式
source_pattern = "verl_npu.{category}.{module_name}"
target_pattern = "verl.{category}.{module_name}"

# 例如：
# verl_npu.models.transformer_model -> verl.models.transformer_model
# verl_npu.workers.npu_worker -> verl.workers.npu_worker
```

### 2. 模块组织

```python
# 按功能分组模块别名
def setup_feature_based_aliases():
    """按功能分组设置模块别名"""
    
    feature_groups = {
        "core": [
            ("verl_npu.core.context", "verl.core.context"),
            ("verl_npu.core.device", "verl.core.device"),
        ],
        "models": [
            ("verl_npu.models.base", "verl.models.base"),
            ("verl_npu.models.transformer", "verl.models.transformer"),
        ],
        "training": [
            ("verl_npu.training.trainer", "verl.training.trainer"),
            ("verl_npu.training.optimizer", "verl.training.optimizer"),
        ]
    }
    
    for feature, modules in feature_groups.items():
        print(f"Setting up {feature} module aliases...")
        try:
            inject_module_aliases_batch(modules)
            print(f"✓ {feature} aliases completed")
        except RuntimeError as e:
            print(f"✗ {feature} aliases failed: {e}")
```

## 故障排除

### 常见问题

1. **模块已存在错误**：
```python
# 如果目标模块已存在，inject_module_alias 会直接返回 True
# 这是正常行为，不是错误
```

2. **导入顺序问题**：
```python
# 确保在任何使用别名的导入之前注入别名
bootstrap_default_aliases()  # 必须在这之前
from verl.workers.something import Something  # 这之后
```

3. **符号不存在**：
```python
# 检查源模块是否真的包含指定的符号
import verl_npu.source_module
print(dir(verl_npu.source_module))  # 查看可用符号
```
