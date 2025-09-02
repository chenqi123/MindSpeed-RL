# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.

"""
Core module for NPU plugin framework.

This module provides:
1. Variable-level patching framework for dicts and lists
2. Module-level patching framework for classes and modules  
3. Module injection utilities for aliases and symbols
4. Conditional patching support for all patch types
"""

from .variable_patcher import (
    # Core classes
    NPUVariablePatcher,
    PatchOperation,
    DictPatch,
    ListPatch,
    TargetDict,
    TargetList,
    # Enums
    DictMode,
    ListMode,
    # Factory functions
    dict_patch,
    list_patch,
    dict_target,
    list_target,
    patch,
    target,
    # Convenience aliases
    D,
    L,
    T,
)

from .module_patcher import (
    # Module patch main classes
    NPUPatchHelper,
)

from .module_injection import (
    # Module injection utilities
    inject_module_alias,
    bootstrap_default_aliases,
)

from .conditional_patch import (
    # Conditional patch main classes
    conditional,
    ConditionalPatch,
    # NPU condition functions
    is_torch_npu_available,
    is_npu_available,
    # Utility functions
    should_patch_method,
    get_class_condition,
)

from .patch_utils import (
    # Patch utility functions
    get_patch_summary,
    print_patch_summary,
    record_patch_entry,
)

__all__ = [
    # Variable patch - Main classes
    'NPUVariablePatcher',
    'PatchOperation',
    'DictPatch',
    'ListPatch',
    'TargetDict',
    'TargetList',
    # Variable patch - Enums
    'DictMode',
    'ListMode',
    # Variable patch - Factory functions
    'dict_patch',
    'list_patch',
    'dict_target',
    'list_target',
    'patch',
    'target',
    # Variable patch - Convenience aliases
    'D',
    'L',
    'T',
    
    # Module patch - Main classes
    'NPUPatchHelper',
    
    # Module injection - Utilities
    'inject_module_alias',
    'bootstrap_default_aliases',
    
    # Conditional patch - Main classes
    'conditional',
    'ConditionalPatch',
    # Conditional patch - NPU conditions
    'is_torch_npu_available',
    'is_npu_available',
    # Conditional patch - Utilities
    'should_patch_method',
    'get_class_condition',
    
    # Patch utilities
    'get_patch_summary',
    'print_patch_summary',
    'record_patch_entry',
]
