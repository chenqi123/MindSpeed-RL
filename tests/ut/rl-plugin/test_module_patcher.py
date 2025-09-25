import importlib.util
import re
import sys
import types
import logging
from pathlib import Path
from types import ModuleType
from unittest.mock import patch, MagicMock

import pytest
from verl_npu.core.module_patcher import NPUPatchHelper
from verl_npu.core.patch_utils import _PATCH_SUMMARY

from tests.test_tools.dist_test import DistributedTest


class TargetClass:
    pass


mock_module = ModuleType("mock_module")


class TestModulePatcher(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_patch_class_success(self, caplog):
        class PatchClass(NPUPatchHelper[TargetClass]):
            new_field = "added field"

            def new_method(self):
                return "added method"

            @classmethod
            def new_classmethod(cls):
                return "added classmethod"

        with caplog.at_level(logging.INFO):
            PatchClass.apply_patch()

        assert hasattr(TargetClass, "new_field")
        assert TargetClass.new_field == "added field"

        instance = TargetClass()
        assert instance.new_method() == "added method"
        assert TargetClass.new_classmethod() == "added classmethod"

        expected_messages = [
            "PatchClass added TargetClass.new_field",
            "PatchClass added TargetClass.new_method",
            "PatchClass added TargetClass.new_classmethod",
        ]
        logged_messages = [record.message for record in caplog.records]

        for msg in expected_messages:
            assert msg in logged_messages, f"Expected log message not found: {msg}"


    def test_patch_module_success(self, caplog):
        class PatchModule(NPUPatchHelper[mock_module]):
            NEW_CONSTANT = "added constant"

            @staticmethod
            def new_function():
                return "added function"

        with caplog.at_level(logging.INFO):
            PatchModule.apply_patch()

        assert hasattr(mock_module, "NEW_CONSTANT")
        assert mock_module.NEW_CONSTANT == "added constant"

        assert mock_module.new_function() == "added function"

        expected_messages = [
            "PatchModule added mock_module.NEW_CONSTANT",
            "PatchModule added mock_module.new_function",
        ]
        logged_messages = [record.message for record in caplog.records]

        for msg in expected_messages:
            assert msg in logged_messages, f"Expected log message not found: {msg}"

    def test_patch_conflict(self):
        class FirstPatch(NPUPatchHelper[TargetClass]):
            conflicting_field = "first value"

        class SecondPatch(NPUPatchHelper[TargetClass]):
            conflicting_field = "second value"

        _PATCH_SUMMARY.clear()
        FirstPatch.apply_patch()

        assert len(_PATCH_SUMMARY) == 1
        assert _PATCH_SUMMARY[0]["target"] == "test_module_patcher.TargetClass"
        assert "conflicting_field" in [c["name"] for c in _PATCH_SUMMARY[0]["changes"]]

        with pytest.raises(ValueError, match=r"TargetClass\.conflicting_field is already patched"):
            SecondPatch.apply_patch()

    def test_missing_target_in_subclass(self):
        expected = "Subclasses of NPUPatchHelper must be defined as NPUPatchHelper[Target] to specify a patch target"
        pattern = re.escape(expected)

        with pytest.raises(TypeError, match=pattern):
            class BadPatch(NPUPatchHelper):
                pass

    def test_invalid_target(self):
        with pytest.raises(TypeError, match=r"can only target a class or module"):
            class BadPatch(NPUPatchHelper['bad_target']):
                pass

    def test_skip_special_attributes(self):
        original_dict = TargetClass.__dict__

        class SkipPatch(NPUPatchHelper[TargetClass]):
            __dict__ = "should be skipped"
            normal_attr = "should be added"

        SkipPatch.apply_patch()

        assert TargetClass.__dict__ is not "should be skipped"
        assert isinstance(TargetClass.__dict__, type(original_dict))

        assert hasattr(TargetClass, "normal_attr")
        assert TargetClass.normal_attr == "should be added"

    def test_replace_existing_attribute(self, caplog):
        class OriginalClass:
            existing_attr = "original value"

        class ReplacePatch(NPUPatchHelper[OriginalClass]):
            existing_attr = "patched value"

        _PATCH_SUMMARY.clear()
        with patch("verl_npu.core.patch_utils._is_primary_rank", return_value=True), caplog.at_level(logging.INFO):
            ReplacePatch.apply_patch()

        assert OriginalClass.existing_attr == "patched value"
        assert caplog.records[0].message == "ReplacePatch replaced OriginalClass.existing_attr"

        assert len(_PATCH_SUMMARY) == 1
        change = _PATCH_SUMMARY[0]["changes"][0]
        assert change["name"] == "existing_attr"
        assert change["action"] == "replaced"
        assert change["kind"] == "attribute"

    def test_patch_tracking(self):
        class TrackPatch(NPUPatchHelper[TargetClass]):
            tracked_attr = "tracked"

        TrackPatch.apply_patch()

        assert "tracked_attr" in TargetClass._npu_patches
        assert TargetClass._npu_patches["tracked_attr"] is TrackPatch

    def test_nested_patches(self):
        class BasePatch(NPUPatchHelper[TargetClass]):
            base_attr = "base"

        class NestedPatch(NPUPatchHelper[BasePatch]):
            nested_attr = "nested"

        BasePatch.apply_patch()
        NestedPatch.apply_patch()

        assert hasattr(BasePatch, "nested_attr")
        assert BasePatch.nested_attr == "nested"

    def test_rebind_methodtype_to_target(self):

        class SourceClass:
            @classmethod
            def get_name(cls):
                return cls.__name__

        bound_method = types.MethodType(SourceClass.get_name.__func__, SourceClass)

        class MyPatch(NPUPatchHelper[TargetClass]):
            my_method = bound_method

        MyPatch.apply_patch()

        assert hasattr(TargetClass, 'my_method')
        assert TargetClass.my_method() == "TargetClass"
        assert TargetClass.my_method.__self__ is TargetClass
        assert TargetClass.my_method.__func__ is SourceClass.get_name.__func__