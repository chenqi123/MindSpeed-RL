import sys
import importlib.util
import subprocess
from types import ModuleType
from pathlib import Path
from packaging import version as pkg_version


ROOT_DIR = Path(__file__).parent.parent.parent.parent
VERL_NPU_BASE_PATH = ROOT_DIR / "rl-plugin" / "verl_npu"
VERL_NPU_CORE_PATH = VERL_NPU_BASE_PATH / "core"
CHECK_TRIGGER = "test_npu_flash_attention_patch.py"


def get_transformers_version():
    try:
        import transformers
        return transformers.__version__
    except ImportError:
        return None


def create_fake_package(name, path):
    pkg = ModuleType(name)
    pkg.__file__ = str(path / "__init__.py")
    pkg.__path__ = [str(path)]
    pkg.__package__ = name
    return pkg


def load_and_register_module(module_name: str, file_path: Path):

    if not file_path.exists():
        print(f"Warning: {file_path} not found, skip {module_name}")
        return None

    parts = module_name.split(".")
    parent_parts = parts[:-1]
    module_short_name = parts[-1]

    parent_pkg = None
    for i in range(1, len(parts)):
        sub_pkg_name = ".".join(parts[:i])
        if sub_pkg_name not in sys.modules:
            sub_pkg = ModuleType(sub_pkg_name)
            sub_pkg.__package__ = sub_pkg_name
            if i == 1:
                pkg_path = file_path.parent.parent if module_name.count(".") > 1 else file_path.parent
            else:
                pkg_path = file_path.parent
            sub_pkg.__path__ = [str(pkg_path)]
            sys.modules[sub_pkg_name] = sub_pkg

            if i > 1:
                parent_pkg_name = ".".join(parts[:i - 1])
                parent_pkg = sys.modules[parent_pkg_name]
                setattr(parent_pkg, parts[i - 1], sub_pkg)

        parent_pkg = sys.modules[sub_pkg_name]

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None:
        raise ImportError(f"Cannot load {module_name} from {file_path}")

    module = importlib.util.module_from_spec(spec)
    module.__package__ = ".".join(parts[:-1]) if parent_parts else module_name

    sys.modules[module_name] = module

    try:
        spec.loader.exec_module(module)
    except Exception as e:
        del sys.modules[module_name]
        raise ImportError(f"Failed to exec_module {module_name}: {e}") from e

    if parent_pkg is not None:
        setattr(parent_pkg, module_short_name, module)

    return module


def setup_env_for_verl_npu():
    if not VERL_NPU_BASE_PATH.exists():
        raise FileNotFoundError(f"verl_npu directory not found: {VERL_NPU_BASE_PATH}")

    verl_npu = create_fake_package("verl_npu", VERL_NPU_BASE_PATH)
    verl_npu_core = create_fake_package("verl_npu.core", VERL_NPU_CORE_PATH)
    sys.modules["verl_npu"] = verl_npu
    sys.modules["verl_npu.core"] = verl_npu_core
    verl_npu.core = verl_npu_core

    verl_npu_core_to_load = [
        ("verl_npu.core.patch_utils", VERL_NPU_BASE_PATH / "core" / "patch_utils.py"),
        ("verl_npu.core.module_patcher", VERL_NPU_BASE_PATH / "core" / "module_patcher.py"),
        ("verl_npu.core.variable_patcher", VERL_NPU_BASE_PATH / "core" / "variable_patcher.py"),
        ("verl_npu.core.conditional_patch", VERL_NPU_BASE_PATH / "core" / "conditional_patch.py"),
        ("verl_npu.core.module_injection", VERL_NPU_BASE_PATH / "core" / "module_injection.py"),

    ]

    for core_module_name, core_file_path in verl_npu_core_to_load:
        mod = load_and_register_module(core_module_name, core_file_path)
        if mod is None:
            raise RuntimeError(f"Module {core_module_name} not found or failed to load")
        print(f"Successfully loaded {mod.__name__}")

    core_init_path = VERL_NPU_CORE_PATH / "__init__.py"
    core_spec = importlib.util.spec_from_file_location("verl_npu.core", str(core_init_path))
    if core_spec is None:
        raise ImportError("Cannot load verl_npu.core.__init__")

    try:
        core_spec.loader.exec_module(sys.modules["verl_npu.core"])
    except Exception as core_e:
        raise ImportError(f"Failed to exec __init__.py: {core_e}") from core_e

    other_modules_to_load = [
        # transformers_npu
        ("verl_npu.transformers_npu", VERL_NPU_BASE_PATH / "transformers_npu" / "__init__.py"),
        ("verl_npu.transformers_npu.qwen2_patch", VERL_NPU_BASE_PATH / "transformers_npu" / "qwen2_patch.py"),

        # utils
        ("verl_npu.utils", VERL_NPU_BASE_PATH / "utils" / "__init__.py"),
        ("verl_npu.utils.seqlen_balancing", VERL_NPU_BASE_PATH / "utils" / "seqlen_balancing.py"),
    ]

    for other_module_name, other_file_path in other_modules_to_load:
        mod = load_and_register_module(other_module_name, other_file_path)
        if mod is None:
            raise RuntimeError(f"Module {other_module_name} not found or failed to load")
        print(f"Successfully loaded {mod.__name__}")


def pytest_configure(config):
    if not config.args:
        pytest.exit("No test file specified", 1)

    setup_env_for_verl_npu()

    test_file_path = Path(config.args[0])
    test_file_name = test_file_path.name

    if test_file_name == CHECK_TRIGGER:
        import pytest
        tf_version = get_transformers_version()
        if tf_version is None:
            print(f"Skip {CHECK_TRIGGER}: 'transformers' not installed.")
            pytest.exit("", 1)

        try:
            parsed_version = pkg_version.parse(tf_version)
        except Exception as e:
            print(f"Failed to parse transformers version '{tf_version}': {e}")
            pytest.exit(f"Version parse error: {e}", 1)

        if parsed_version < pkg_version.parse("4.55.1"):
            print(f"Skip {CHECK_TRIGGER}: transformers version {tf_version} < 4.55.1")
            pytest.exit("", 0)

        try:
            tf_module_name = "verl_npu.transformers_npu.npu_flash_attention_patch"
            tf_module_path = VERL_NPU_BASE_PATH / "transformers_npu" / "npu_flash_attention_patch.py"
            tf_mod = load_and_register_module(tf_module_name, tf_module_path)
            if tf_mod is None:
                raise RuntimeError(f"Module {tf_module_name} not found or failed to load")
            print(f"Successfully loaded {tf_mod.__name__}")
        except Exception as e:
            print(f"Failed to load npu_flash_attention_patch: {e}")
            pytest.exit(f"Module load failed: {e}", 1)
