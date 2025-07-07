# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

__all__ = [
    'get_npu_deployment',
    'RayActorGroup',
    'RayActorGroupMs',
]


from .launcher import RayActorGroup, get_npu_deployment
from .launcher_ms import RayActorGroupMs
