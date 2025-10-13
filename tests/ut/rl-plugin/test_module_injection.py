import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from verl_npu.core.module_injection import (
    inject_module_alias,
    inject_module_aliases_batch,
    bootstrap_default_aliases,
)

from tests.test_tools.dist_test import DistributedTest


def create_module_hierarchy(module_name: str) -> None:
    parts = module_name.split('.')
    mod = None
    for i, part in enumerate(parts):
        name = '.'.join(parts[:i + 1])
        if name not in sys.modules:
            new_mod = types.ModuleType(name)
            new_mod.__package__ = '.'.join(parts[:i])
            sys.modules[name] = new_mod
            if mod is not None:
                setattr(mod, part, new_mod)
            mod = new_mod
        else:
            mod = sys.modules[name]


def create_parent_package(module_name: str) -> None:
    if '.' in module_name:
        parent_name = module_name.rsplit('.', 1)[0]
        create_module_hierarchy(parent_name)


@pytest.fixture()
def cleanup_sys_modules():
    injected = []

    def track(*names):
        for name in names:
            parts = name.split('.')
            for i in range(1, len(parts) + 1):
                full_name = '.'.join(parts[:i])
                if full_name not in injected:
                    injected.append(full_name)

    yield track

    for name in injected:
        sys.modules.pop(name, None)


@pytest.fixture
def mock_source_module():
    mod = types.ModuleType("test_source_module")

    def dummy_function():
        return "hello"

    mod.DummyClass = type("DummyClass", (), {})
    mod.dummy_function = dummy_function
    mod._private_var = "hidden"
    mod.public_var = "public"
    return mod


class TestModuleInjection(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_inject_module_alias_success(self, cleanup_sys_modules, mock_source_module):
        source_name = "test_source_module"
        target_name = "target.package.module"

        sys.modules[source_name] = mock_source_module
        cleanup_sys_modules(source_name, target_name)

        create_parent_package(target_name)

        result = inject_module_alias(source_module_name=source_name, target_module_name=target_name)
        assert result is True

        assert target_name in sys.modules
        target_mod = sys.modules[target_name]

        assert hasattr(target_mod, "DummyClass")
        assert hasattr(target_mod, "dummy_function")
        assert hasattr(target_mod, "public_var")
        assert not hasattr(target_mod, "_private_var")

        parent_mod = sys.modules["target.package"]
        assert hasattr(parent_mod, "module")
        assert parent_mod.module is target_mod

    def test_inject_module_alias_with_export_symbols(self, cleanup_sys_modules, mock_source_module):
        source_name = "test_source_module"
        target_name = "target.export.module"
        export_symbols = ["dummy_function"]

        sys.modules[source_name] = mock_source_module
        cleanup_sys_modules(source_name, target_name)

        create_parent_package(target_name)

        result = inject_module_alias(
            source_module_name=source_name,
            target_module_name=target_name,
            export_symbols=export_symbols
        )
        assert result is True

        target_mod = sys.modules[target_name]
        assert hasattr(target_mod, "dummy_function")
        assert not hasattr(target_mod, "DummyClass")

    def test_inject_module_alias_target_already_exists(self, cleanup_sys_modules, mock_source_module):
        source_name = "test_source_module"
        target_name = "existing.target.module"

        sys.modules[source_name] = mock_source_module
        create_module_hierarchy(target_name)
        cleanup_sys_modules(source_name, target_name)

        result = inject_module_alias(source_module_name=source_name, target_module_name=target_name)
        assert result is True

    def test_inject_module_alias_source_not_found(self, cleanup_sys_modules):
        source_name = "nonexistent.module"
        target_name = "target.module"

        cleanup_sys_modules(target_name)
        create_parent_package(target_name)

        result = inject_module_alias(source_module_name=source_name, target_module_name=target_name)
        assert result is False

    def test_inject_module_alias_single_level(self, cleanup_sys_modules, mock_source_module):
        source_name = "test_source_module"
        target_name = "simple_module"

        sys.modules[source_name] = mock_source_module
        cleanup_sys_modules(source_name, target_name)

        result = inject_module_alias(source_module_name=source_name, target_module_name=target_name)
        assert result is True

        assert target_name in sys.modules

    def test_inject_module_aliases_batch_success(self, cleanup_sys_modules, mock_source_module):
        module_pairs = [
            ("src.mod1", "target.mod1"),
            ("src.mod2", "target.mod2"),
        ]

        src1 = types.ModuleType("src.mod1")
        src2 = types.ModuleType("src.mod2")
        sys.modules["src.mod1"] = src1
        sys.modules["src.mod2"] = src2
        cleanup_sys_modules("src.mod1", "src.mod2", "target.mod1", "target.mod2")

        create_parent_package("target.mod1")
        create_parent_package("target.mod2")

        with patch("verl_npu.core.module_injection.inject_module_alias") as mock_inject:
            mock_inject.return_value = True
            inject_module_aliases_batch(module_pairs)

        assert mock_inject.call_count == 2

    def test_inject_module_aliases_batch_failure(self, cleanup_sys_modules):
        module_pairs = [("src.mod", "target.mod")]
        cleanup_sys_modules("target.mod")
        create_parent_package("target.mod")

        with patch("verl_npu.core.module_injection.inject_module_alias") as mock_inject:
            mock_inject.return_value = False
            with pytest.raises(RuntimeError, match="Failed to bootstrap module alias from 'src.mod' to 'target.mod'"):
                inject_module_aliases_batch(module_pairs)

    def test_bootstrap_default_aliases(self, cleanup_sys_modules, monkeypatch):
        source_name = "verl_npu.workers.sharding_manager.hybrid_tp_config"
        create_module_hierarchy(source_name)

        target_name = "verl.workers.sharding_manager.hybrid_tp_config"
        create_parent_package(target_name)

        with patch("verl_npu.core.module_injection.inject_module_aliases_batch") as mock_batch:
            bootstrap_default_aliases()

        mock_batch.assert_called_once()
        pairs = mock_batch.call_args[0][0]
        assert len(pairs) == 1
        assert pairs[0] == (source_name, target_name)