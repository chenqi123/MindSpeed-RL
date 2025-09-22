# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
from mindspeed_rl.config_cls.mindstudio_config import ProfilerConfig, MsprobeConfig


class TestProfilerConfig:
    """测试ProfilerConfig类"""
    
    def test_default_values(self):
        """测试默认值是否正确设置"""
        config = ProfilerConfig({})
        
        assert config.role == ""
        assert config.profile is False
        assert config.mstx is False
        assert config.stage == "all"
        assert config.profile_save_path == ""
        assert config.profile_export_type == "text"
        assert config.profile_level == "level0"
        assert config.profile_with_memory is False
        assert config.profile_record_shapes is False
        assert config.profile_with_cpu is True
        assert config.profile_with_npu is True
        assert config.profile_with_module is False
        assert config.profile_step_start == 1
        assert config.profile_step_end == 2
        assert config.profile_analysis is False
        assert config.profile_ranks == "all"
    
    def test_update_with_config_dict(self):
        """测试通过配置字典更新值"""
        config_dict = {
            "profile": True,
            "mstx": True,
            "stage": "actor_generate",
            "profile_save_path": "/path/to/save",
            "profile_export_type": "db",
            "profile_level": "level1",
            "profile_with_memory": True,
            "profile_record_shapes": True,
            "profile_with_cpu": False,
            "profile_with_npu": False,
            "profile_with_module": True,
            "profile_step_start": 5,
            "profile_step_end": 10,
            "profile_analysis": True,
            "profile_ranks": "0,1"
        }
        
        config = ProfilerConfig(config_dict, role="test_role")
        
        assert config.role == "test_role"
        assert config.profile is True
        assert config.mstx is True
        assert config.stage == "actor_generate"
        assert config.profile_save_path == "/path/to/save"
        assert config.profile_export_type == "db"
        assert config.profile_level == "level1"
        assert config.profile_with_memory is True
        assert config.profile_record_shapes is True
        assert config.profile_with_cpu is False
        assert config.profile_with_npu is False
        assert config.profile_with_module is True
        assert config.profile_step_start == 5
        assert config.profile_step_end == 10
        assert config.profile_analysis is True
        assert config.profile_ranks == "0,1"
    
    def test_partial_update(self):
        """测试部分更新配置"""
        config_dict = {
            "profile": True,
            "profile_save_path": "/partial/path"
        }
        
        config = ProfilerConfig(config_dict)
        
        # 更新的值
        assert config.profile is True
        assert config.profile_save_path == "/partial/path"
        
        # 保持默认值的属性
        assert config.mstx is False
        assert config.stage == "all"
        assert config.profile_export_type == "text"


class TestMsprobeConfig:
    """测试MsprobeConfig类"""
    
    def test_default_values(self):
        """测试默认值是否正确设置"""
        config = MsprobeConfig({})
        
        assert config.role == ""
        assert config.msprobe is False
        assert config.dump_path == "./msprobe_dump"
        assert config.key_data_dump is False
        assert config.configurations_dump is False
        assert config.actor_train_dump is False
        assert config.actor_infer_dump is False
        assert config.token_range_start == 0
        assert config.token_range_end == 0
        assert config.reference_dump is False
        assert config.critic_train_dump is False
        assert config.step_start == 0
        assert config.step_end == 0
    
    def test_update_with_config_dict(self):
        """测试通过配置字典更新值"""
        config_dict = {
            "msprobe": True,
            "dump_path": "/custom/dump/path",
            "key_data_dump": True,
            "configurations_dump": True,
            "actor_train_dump": True,
            "actor_infer_dump": True,
            "token_range_start": 10,
            "token_range_end": 20,
            "reference_dump": True,
            "critic_train_dump": True,
            "step_start": 5,
            "step_end": 15
        }
        
        config = MsprobeConfig(config_dict, role="test_msprobe")
        
        assert config.role == "test_msprobe"
        assert config.msprobe is True
        assert config.dump_path == "/custom/dump/path"
        assert config.key_data_dump is True
        assert config.configurations_dump is True
        assert config.actor_train_dump is True
        assert config.actor_infer_dump is True
        assert config.token_range_start == 10
        assert config.token_range_end == 20
        assert config.reference_dump is True
        assert config.critic_train_dump is True
        assert config.step_start == 5
        assert config.step_end == 15
    
    def test_partial_update(self):
        """测试部分更新配置"""
        config_dict = {
            "msprobe": True,
            "dump_path": "/partial/dump/path",
            "token_range_start": 5
        }
        
        config = MsprobeConfig(config_dict)
        
        # 更新的值
        assert config.msprobe is True
        assert config.dump_path == "/partial/dump/path"
        assert config.token_range_start == 5
        
        # 保持默认值的属性
        assert config.key_data_dump is False
        assert config.configurations_dump is False
        assert config.token_range_end == 0