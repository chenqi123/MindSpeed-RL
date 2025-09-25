import importlib
import importlib.util
import importlib.metadata
import logging
import re
import sys
import types
from pathlib import Path
from types import ModuleType
from unittest.mock import patch, MagicMock

import pytest
from verl_npu.core.module_patcher import NPUPatchHelper
from verl_npu.core.patch_utils import (
    get_patch_summary,
    print_patch_summary,
    record_patch_entry,
    _PATCH_SUMMARY,
    _qualname,
    _is_primary_rank,
    _is_package_available,
    is_torch_npu_available,
)

from tests.test_tools.dist_test import DistributedTest


class TargetClass:
    pass


mock_module = ModuleType("mock_module")


class TestPatchUtils(DistributedTest):
    world_size = 1
    is_dist_test = False

    @pytest.fixture(autouse=True)
    def clear_cache(self):
        """每个测试前后清除 lru_cache"""
        is_torch_npu_available.cache_clear()
        yield
        is_torch_npu_available.cache_clear()

    def test_apply_patch_records_summary(self):

        class DemoClass(NPUPatchHelper[TargetClass]):
            new_field_attr = "added field"

            def demo_method(self):
                return "added method"

            @classmethod
            def demo_classmethod(cls):
                return "added classmethod"

        _PATCH_SUMMARY.clear()
        DemoClass.apply_patch()

        assert len(_PATCH_SUMMARY) == 1
        record = _PATCH_SUMMARY[0]
        assert record["target"] == "test_patch_utils.TargetClass"
        assert record["patch_class"] == "test_patch_utils.DemoClass"

        changes = record["changes"]
        assert len(changes) == 3

        expected_changes = [
            {"name": "new_field_attr", "action": "added", "kind": "attribute"},
            {"name": "demo_method", "action": "added", "kind": "callable"},
            {"name": "demo_classmethod", "action": "added", "kind": "classmethod"},
        ]

        for i, expected in enumerate(expected_changes):
            assert changes[i]["name"] == expected["name"]
            assert changes[i]["action"] == expected["action"]
            assert changes[i]["kind"] == expected["kind"]

    def test_get_patch_summary_returns_copy(self):
        _PATCH_SUMMARY.clear()
        _PATCH_SUMMARY.append({"test": "entry"})

        summary = get_patch_summary()
        summary.append({"mutated": "entry"})

        assert len(_PATCH_SUMMARY) == 1
        assert len(summary) == 2

    def test_print_patch_summary_rank0(self, caplog):
        _PATCH_SUMMARY.clear()
        _PATCH_SUMMARY.append({
            "target": "MyClass",
            "patch_class": "MyPatch",
            "changes": [
                {"action": "added", "kind": "attribute", "name": "x"},
                {"action": "added", "kind": "callable", "name": "func"},
            ],
        })

        with patch("verl_npu.core.patch_utils._is_primary_rank", return_value=True), caplog.at_level(logging.INFO):
            print_patch_summary()

        output = caplog.text

        assert "NPU Patch Summary" in output
        assert "1. Target: MyClass" in output
        assert "Patch : MyPatch" in output
        assert "Changes:" in output
        assert "- added    attribute   x" in output
        assert "- added    callable    func" in output

    def test_print_patch_summary_non_rank0(self, caplog):
        _PATCH_SUMMARY.clear()
        _PATCH_SUMMARY.append({"dummy": "entry"})

        with patch("verl_npu.core.patch_utils._is_primary_rank", return_value=False), caplog.at_level(logging.INFO):
            print_patch_summary()

        assert "NPU Patch Summary" not in caplog.text

    def test_record_patch_entry(self):
        _PATCH_SUMMARY.clear()

        changes = [{"action": "injected", "kind": "module", "name": "my_module"}]
        record_patch_entry("target_module", "Injector", changes)

        assert len(_PATCH_SUMMARY) == 1
        record = _PATCH_SUMMARY[0]
        assert record["target"] == "target_module"
        assert record["patch_class"] == "Injector"
        assert record["changes"] == changes

    def test_qualname(self):
        assert _qualname(TargetClass) == "test_patch_utils.TargetClass"
        assert _qualname(mock_module) == "mock_module"
        assert _qualname("raw_string") == "'raw_string'"

    def test_is_primary_rank_with_and_without_torch(self):

        with patch("verl_npu.core.patch_utils.logger.warning") as mock_warn:
            mock_warn.reset_mock()
            mock_dist = MagicMock()
            mock_dist.is_available.return_value = False
            mock_dist.is_initialized.return_value = False

            with patch.dict("sys.modules", {
                "torch.distributed": mock_dist,
                "torch": MagicMock(distributed=mock_dist)
            }):
                with patch.dict("os.environ", {"RANK": "0"}):
                    assert _is_primary_rank() is True
                with patch.dict("os.environ", {"RANK": "1"}):
                    assert _is_primary_rank() is False
                assert mock_warn.call_count == 0

            mock_warn.reset_mock()

            mock_dist.is_available.return_value = True
            mock_dist.is_initialized.return_value = True
            mock_dist.get_rank.return_value = 0

            with patch.dict("sys.modules", {
                "torch.distributed": mock_dist,
                "torch": MagicMock(distributed=mock_dist)
            }):
                assert _is_primary_rank() is True
                mock_dist.get_rank.assert_called()

                mock_dist.get_rank.return_value = 1
                assert _is_primary_rank() is False

            mock_warn.reset_mock()
            orig_torch_distributed = sys.modules.get("torch.distributed")

            try:
                with patch.dict(sys.modules, {"torch.distributed": None}):
                    with patch.dict("os.environ", {"RANK": "0"}):
                        assert _is_primary_rank() is True

                    with patch.dict("os.environ", {"RANK": "1"}):
                        assert _is_primary_rank() is False

                    with patch.dict("os.environ", {"RANK": "invalid"}):
                        assert _is_primary_rank() is True
                        assert mock_warn.call_count >= 1
                        found_warning = False
                        for args, kwargs in mock_warn.call_args_list:
                            if "Invalid value for environment variable RANK" in str(args[0]):
                                found_warning = True
                                break

                        assert found_warning, "Expected warning about invalid RANK was not issued"

                    assert any(
                        "No module named 'torch'" in str(args[0]) or "torch.distributed not available" in str(args[0]) for
                        args, _ in mock_warn.call_args_list)

            finally:
                if orig_torch_distributed is not None:
                    sys.modules["torch.distributed"] = orig_torch_distributed

            mock_warn.reset_mock()

            mock_dist.get_rank.side_effect = RuntimeError("Mock get_rank error")

            with patch.dict("sys.modules", {
                "torch.distributed": mock_dist,
                "torch": MagicMock(distributed=mock_dist)
            }):
                with patch.dict("os.environ", {"RANK": "0"}):
                    assert _is_primary_rank() is True
                    assert mock_warn.call_count >= 1
                    assert any(
                        "Unexpected error checking torch.distributed rank" in str(args[0]) for args, _ in mock_warn.call_args_list)

    def test__is_package_available_not_found(self):
        with patch("importlib.util.find_spec", return_value=None):
            assert _is_package_available("nonexistent") is False

    def test__is_package_available_found_metadata_found(self):
        with patch("importlib.util.find_spec", return_value=MagicMock()), \
                patch("importlib.metadata.metadata", return_value={"version": "1.0"}):
            assert _is_package_available("torch") is True

    def test__is_package_available_found_metadata_not_found(self):
        with patch("importlib.util.find_spec", return_value=MagicMock()), \
                patch("importlib.metadata.metadata") as mock_metadata:
            mock_metadata.side_effect = importlib.metadata.PackageNotFoundError("torch")
            assert _is_package_available("torch") is False

    @pytest.mark.parametrize(
        "has_torch, has_torch_npu, has_npu_attr, is_available, expected",
        [
            (False, False, False, False, False),
            (True, False, False, False, False),
            (True, True, False, False, False),
            (True, True, True, False, False),
            (True, True, True, True, True),
        ]
    )
    def test_is_torch_npu_available_parametrized(self, has_torch, has_torch_npu, has_npu_attr, is_available, expected):
        mock_torch = MagicMock()
        if has_npu_attr:
            type(mock_torch).npu = MagicMock()
            mock_torch.npu.is_available.return_value = is_available
        else:
            if hasattr(mock_torch, "npu"):
                delattr(mock_torch, "npu")

        torch_npu_module = MagicMock() if has_torch_npu else None

        with patch("verl_npu.core.patch_utils._is_package_available", return_value=has_torch), \
                patch("importlib.util.find_spec") as mock_find_spec, \
                patch.dict(sys.modules, {
                    "torch": mock_torch,
                    "torch_npu": torch_npu_module
                }):
            mock_find_spec.return_value = MagicMock() if has_torch_npu else None

            assert is_torch_npu_available() is expected