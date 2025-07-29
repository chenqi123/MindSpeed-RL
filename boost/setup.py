import os
import sys
import sysconfig
import subprocess
from setuptools import setup, find_packages
from setuptools.command.develop import develop
from setuptools.command.install import install


def inject_verl_plugin(custom_path=None):
    print("Starting verl plugin injection...")
    
    if 'VERL_PATH' in os.environ:
        verl_path = os.path.join(os.environ['VERL_PATH'], "verl")
        print(f"Using verl path from environment variable: {verl_path}")
    elif custom_path:
        verl_path = custom_path
        print(f"Using custom verl path: {verl_path}")
    else:
        print("Searching for verl package automatically...")
        paths_to_try = [
            sysconfig.get_paths()["purelib"],
            sysconfig.get_paths()["platlib"],
        ] + sys.path
        
        verl_path = None
        for path in paths_to_try:
            if not path:
                continue
                
            candidate = os.path.join(path, "verl")
            if os.path.exists(candidate) and os.path.isdir(candidate):
                verl_path = candidate
                break
        
        if not verl_path:
            try:
                result = subprocess.run(
                    [sys.executable, "-m", "pip", "show", "verl"],
                    capture_output=True,
                    text=True,
                    check=True
                )
                for line in result.stdout.splitlines():
                    if line.startswith("Location:"):
                        verl_path = os.path.join(line.split(": ")[1], "verl")
                        break
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                print(f"pip show failed: {e}")
    
    if not verl_path:
        print("Error: verl package not found. Please specify with VERL_PATH environment variable.")
        return False
    
    print(f"Found verl at: {verl_path}")
    
    init_file = os.path.join(verl_path, "__init__.py")
    if not os.path.exists(init_file):
        print(f"Error: verl initialization file not found: {init_file}")
        return False

    import_content = """
# NPU acceleration support added by mindspeed-rl plugin
from verl.utils.device import is_npu_available

if is_npu_available:
    import verl_npu
    print("NPU acceleration enabled for verl")
"""
    
    try:
        with open(init_file, "r") as f:
            content = f.read()
    except Exception as e:
        print(f"Error reading {init_file}: {e}")
        return False
    
    if import_content in content:
        print(f"Info: {init_file} already contains NPU acceleration import")
    else:
        try:
            with open(init_file, "a") as f:
                f.write(import_content)
            print(f"Successfully modified {init_file} to add NPU acceleration support")
        except Exception as e:
            print(f"Error writing to {init_file}: {e}")
            return False
    
    linear_cross_entropy_file = os.path.join(verl_path, "utils", "kernel", "linear_cross_entropy.py")
    if not os.path.exists(linear_cross_entropy_file):
        print(f"Warning: linear_cross_entropy file not found: {linear_cross_entropy_file}")
        return True
    
    line_to_comment = "from . import kernels"
    
    try:
        with open(linear_cross_entropy_file, "r") as f:
            lines = f.readlines()
        
        modified = False
        new_lines = []
        for line in lines:
            if line.strip() == line_to_comment:
                new_lines.append(f"# {line}")
                print(f"Commented out line in {linear_cross_entropy_file}: {line.strip()}")
                modified = True
            else:
                new_lines.append(line)
        
        if modified:
            with open(linear_cross_entropy_file, "w") as f:
                f.writelines(new_lines)
            print(f"Successfully modified {linear_cross_entropy_file}")
        else:
            already_commented = any(f"# {line_to_comment}" in line for line in lines)
            if already_commented:
                print(f"Info: line already commented in {linear_cross_entropy_file}")
            else:
                print(f"Warning: line to comment not found in {linear_cross_entropy_file}: {line_to_comment}")
    
    except Exception as e:
        print(f"Error modifying {linear_cross_entropy_file}: {e}")
        return False
    
    return True


def inject_vllm_plugin():
    print("Searching for vllm package automatically...")
    paths_to_try = [
        sysconfig.get_paths()["purelib"],
        sysconfig.get_paths()["platlib"],
    ] + sys.path
    
    vllm_path = None
    for path in paths_to_try:
        if not path:
            continue
            
        candidate = os.path.join(path, "vllm")
        if os.path.exists(candidate) and os.path.isdir(candidate):
            vllm_path = candidate
            break
    
    if not vllm_path:
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "show", "vllm"],
                capture_output=True,
                text=True,
                check=True
            )
            for line in result.stdout.splitlines():
                if line.startswith("Location:"):
                    vllm_path = os.path.join(line.split(": ")[1], "vllm")
                    break
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"pip show failed: {e}")
    
    if not vllm_path:
        print("Error: vllm package not found. Please specify with VLLM_PATH environment variable.")
        return False
    
    print(f"Found vllm at: {vllm_path}")

    fp8_utils_file = os.path.join(vllm_path, "model_executor", "layers", "quantization", "utils", "fp8_utils.py")
    if not os.path.exists(fp8_utils_file):
        print(f"Warning: linear_cross_entropy file not found: {fp8_utils_file}")
    else:
        line_to_change = "from typing import Any, Callable"

        try:
            with open(fp8_utils_file, "r") as f:
                lines = f.readlines()
            
            modified = False
            new_lines = []
            for line in lines:
                if line_to_change in line.strip() and 'List' not in line.strip():
                    new_lines.append(f"{line[:-1]}, List\n")
                    print(f"Commented out line in {fp8_utils_file}: {line.strip()}")
                    modified = True
                elif 'list' in line:
                    new_lines.append(line.replace('list','List'))
                    modified = True
                else:
                    new_lines.append(line)
            
            if modified:
                with open(fp8_utils_file, "w") as f:
                    f.writelines(new_lines)
                print(f"Successfully modified {fp8_utils_file}")
            else:
                already_commented = any(f"List" in line for line in lines)
                if already_commented:
                    print(f"Info: line already commented in {fp8_utils_file}")
                else:
                    print(f"Warning: line to comment not found in {fp8_utils_file}: {line_to_change}")
        except Exception as e:
            print(f"Error modifying {fp8_utils_file}: {e}")
            return False

    fused_moe_file = os.path.join(vllm_path, "model_executor", "layers", "fused_moe", "fused_moe.py")
    if not os.path.exists(fused_moe_file):
        print(f"Warning: linear_cross_entropy file not found: {fused_moe_file}")
    else:
        line_to_change = "from typing import Any, Callable"

        try:
            with open(fused_moe_file, "r") as f:
                lines = f.readlines()
            
            modified = False
            new_lines = []
            for line in lines:
                if line_to_change in line.strip() and 'List' not in line.strip():
                    new_lines.append(f"{line[:-1]}, List\n")
                    print(f"Commented out line in {fused_moe_file}: {line.strip()}")
                    modified = True
                elif 'list' in line:
                    new_lines.append(line.replace('list','List'))
                    modified = True
                else:
                    new_lines.append(line)
            
            if modified:
                with open(fused_moe_file, "w") as f:
                    f.writelines(new_lines)
                print(f"Successfully modified {fused_moe_file}")
            else:
                already_commented = any(f"List" in line for line in lines)
                if already_commented:
                    print(f"Info: line already commented in {fused_moe_file}")
                else:
                    print(f"Warning: line to comment not found in {fused_moe_file}: {line_to_change}")
        except Exception as e:
            print(f"Error modifying {fused_moe_file}: {e}")
            return False


def clone_and_install_mindspeed():
    repo_dir = os.path.join(os.getcwd(), "mindspeed_repo")
    os.makedirs(repo_dir, exist_ok=True)

    if os.path.exists(repo_dir):
        import shutil
        shutil.rmtree(repo_dir)

    clone_cmd = ["git", "clone", "https://gitee.com/humphrey007/MindSpeed.git", repo_dir]
    try:
        subprocess.run(clone_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Successfully cloned MindSpeed repository to {repo_dir}")
    except subprocess.CalledProcessError as e:
        print(f"Error cloning MindSpeed repository: {e}")
    print(f"Installing MindSpeed core from {repo_dir}...")
    try:
        subprocess.run(["python", "setup.py", "install"], cwd=repo_dir, check=True)
        print("MindSpeed core installed successfully.")
    except subprocess.CalledProcessError as e:
        print(f"Error installing MindSpeed core: {e}")


class CustomInstallCommand(install):
    def run(self):
        super().run()
        print("Running verl injection after standard install...")
        custom_path = os.environ.get('VERL_PATH', None)
        inject_verl_plugin(custom_path)
        inject_vllm_plugin()
        clone_and_install_mindspeed()


class CustomDevelopCommand(develop):
    def run(self):
        super().run()
        print("Running verl injection after develop install...")
        custom_path = os.environ.get('VERL_PATH', None)
        inject_verl_plugin(custom_path)
        inject_vllm_plugin()


def main():
    print("Setting up verl_npu...")
    
    custom_path = None
    i = 0
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg.startswith('--verl-path='):
            custom_path = arg.split('=', 1)[1]
            sys.argv.pop(i)
            break
        elif arg == '--verl-path':
            if i + 1 < len(sys.argv):
                custom_path = sys.argv[i+1]
                sys.argv.pop(i)
                sys.argv.pop(i)
                break
            else:
                print("Error: --verl-path requires a path argument")
                sys.exit(1)
        i += 1
    
    setup(
        name="verl_npu",
        version="0.0.1",
        author="verl-npu team",
        license="Apache 2.0",
        description="verl Ascend backend plugin",
        long_description=open("README.md", encoding="utf-8").read(),
        long_description_content_type="text/markdown",
        packages=find_packages(),
        classifiers=[
            "Programming Language :: Python :: 3.9",
            "Programming Language :: Python :: 3.10",
            "Programming Language :: Python :: 3.11",
            "License :: OSI Approved :: Apache Software License",
            "Intended Audience :: Developers",
            "Intended Audience :: Information Technology",
            "Intended Audience :: Science/Research",
            "Topic :: Scientific/Engineering :: Artificial Intelligence",
            "Topic :: Scientific/Engineering :: Information Analysis",
        ],
        python_requires=">=3.9",
        cmdclass={
            'install': CustomInstallCommand,
            'develop': CustomDevelopCommand,
        },
    )
    
    if custom_path:
        print("Running direct injection from command line argument...")
        inject_verl_plugin(custom_path)


if __name__ == '__main__':
    main()
