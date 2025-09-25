import sys
import importlib.util
import subprocess
from types import ModuleType
from pathlib import Path


_COMMIT_REF = "8365f70e925"        # ← 替换为你的 commit ID
_REPO_URL = "https://github.com/huggingface/transformers.git"
INSTALL_NO_DEPS = True

# 触发文件名（自动化必须按此顺序运行）
INSTALL_TRIGGER = "test_module_injection.py"   # 第一个运行的文件
RESTORE_TRIGGER = "test_seqlen_balancing_patch.py"    # 最后一个运行的文件

# 状态标记文件（确保幂等性）
ROOT_DIR = Path(__file__).parent
BACKUP_FILE = ROOT_DIR / ".transformers_original_version"


def run_pip(*args):
    """安全执行 pip 命令"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", *args])
    except subprocess.CalledProcessError as e:
        pytest.exit(f"❌ pip {' '.join(args)} failed", 1)


def get_transformers_version():
    """获取当前 transformers 版本"""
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
    root_dir = Path(__file__).parent.parent.parent.parent
    verl_npu_base_path = root_dir / "rl-plugin" / "verl_npu"
    verl_npu_core_path = verl_npu_base_path / "core"

    if not verl_npu_base_path.exists():
        raise FileNotFoundError(f"verl_npu directory not found: {verl_npu_base_path}")

    verl_npu = create_fake_package("verl_npu", verl_npu_base_path)
    verl_npu_core = create_fake_package("verl_npu.core", verl_npu_core_path)
    sys.modules["verl_npu"] = verl_npu
    sys.modules["verl_npu.core"] = verl_npu_core

    verl_npu_core_to_load = [
        ("verl_npu.core.patch_utils", verl_npu_base_path / "core" / "patch_utils.py"),
        ("verl_npu.core.module_patcher", verl_npu_base_path / "core" / "module_patcher.py"),
        ("verl_npu.core.variable_patcher", verl_npu_base_path / "core" / "variable_patcher.py"),
        ("verl_npu.core.conditional_patch", verl_npu_base_path / "core" / "conditional_patch.py"),
        ("verl_npu.core.module_injection", verl_npu_base_path / "core" / "module_injection.py"),

    ]

    for core_module_name, core_file_path in verl_npu_core_to_load:
        mod = load_and_register_module(core_module_name, core_file_path)
        if mod is None:
            raise RuntimeError(f"Module {core_module_name} not found or failed to load")
        print(f"Successfully loaded {mod.__name__}")

    core_init_path = verl_npu_core_path / "__init__.py"
    core_spec = importlib.util.spec_from_file_location("verl_npu.core", str(core_init_path))
    if core_spec is None:
        raise ImportError("Cannot load verl_npu.core.__init__")

    try:
        core_spec.loader.exec_module(sys.modules["verl_npu.core"])
    except Exception as core_e:
        raise ImportError(f"Failed to exec __init__.py: {core_e}") from core_e

    other_modules_to_load = [
        # transformers_npu
        ("verl_npu.transformers_npu", verl_npu_base_path / "transformers_npu" / "__init__.py"),
        ("verl_npu.transformers_npu.npu_flash_attention_patch",
         verl_npu_base_path / "transformers_npu" / "npu_flash_attention_patch.py"),
        ("verl_npu.transformers_npu.qwen2_patch", verl_npu_base_path / "transformers_npu" / "qwen2_patch.py"),

        # utils
        ("verl_npu.utils", verl_npu_base_path / "utils" / "__init__.py"),
        ("verl_npu.utils.seqlen_balancing", verl_npu_base_path / "utils" / "seqlen_balancing.py"),
    ]

    for other_module_name, other_file_path in other_modules_to_load:
        mod = load_and_register_module(other_module_name, other_file_path)
        if mod is None:
            raise RuntimeError(f"Module {other_module_name} not found or failed to load")
        print(f"Successfully loaded {mod.__name__}")


def install_custom_transformers():
    """安装指定 commit 的 transformers"""
    print("🗑️  Uninstalling current transformers...")
    run_pip("uninstall", "transformers", "-y")

    git_url = f"git+{_REPO_URL}@{_COMMIT_REF}"
    print(f"🔽 Installing transformers from: {git_url}")
    args = ["install", git_url]
    if INSTALL_NO_DEPS:
        args.append("--no-deps")
    run_pip(*args)

    # 清理缓存
    for key in list(sys.modules.keys()):
        if key.startswith('transformers'):
            del sys.modules[key]

    print("✅ Custom transformers installed")


def restore_original_transformers():
    """恢复原始 transformers 版本"""
    if not BACKUP_FILE.exists():
        print("🟢 No backup found, nothing to restore.")
        return

    orig_ver = BACKUP_FILE.read_text().strip()
    print(f"🔄 Restoring transformers to version: {orig_ver}")

    run_pip("uninstall", "transformers", "-y")

    if orig_ver and orig_ver != "none":
        run_pip("install", f"transformers=={orig_ver}")
    else:
        run_pip("install", "transformers")  # fallback

    # 清理
    BACKUP_FILE.unlink(missing_ok=True)
    for key in list(sys.modules.keys()):
        if key.startswith('transformers'):
            del sys.modules[key]

    print("🎉 Original transformers restored")


def pytest_configure(config):
    """每次运行前：根据文件名决定行为"""
    if not config.args:
        pytest.exit("❌ No test file specified", 1)

    test_file_path = Path(config.args[0])
    test_file_name = test_file_path.name

    # 备份原始版本（仅首次）
    if test_file_name == INSTALL_TRIGGER:
        original_ver = get_transformers_version()
        BACKUP_FILE.write_text(original_ver or "none")
        print(f"📦 Backup original transformers: {original_ver or 'not installed'}")
        install_custom_transformers()

    # 无论哪个文件，都加载 verl_npu 模块
    setup_env_for_verl_npu()


def pytest_unconfigure(config):
    """测试结束后：判断是否恢复"""
    if not config.args:
        pytest.exit("❌ No test file specified", 1)

    test_file_path = Path(config.args[0])
    test_file_name = test_file_path.name

    if test_file_name == RESTORE_TRIGGER:
        restore_original_transformers()
    else:
        print("🟡 Not the last file, skipping restore.")


# setup_env_for_verl_npu()

