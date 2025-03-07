# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
import torch

from mindspeed_llm import megatron_adaptor


def dummy_compile(*compile_args, **compile_kwargs):
    def decorate(fn):
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        return wrapper

    return decorate


torch.compile = dummy_compile
