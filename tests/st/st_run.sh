#!/bin/bash

# 查找所有名为 test_module_entry*.sh 的文件
# 使用 -print0 处理路径中的空格
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
test_scripts=$(find "$SCRIPT_DIR" -name "test_module_entry_*.sh")

for script in $test_scripts; do
    echo "正在执行脚本: $script"
    sh "$script"
    return_code=$?
    # 执行脚本，并捕获错误
    if [ $return_code -eq 0 ]; then
        echo "$script 执行成功，返回码为：0"
    else
        echo "$script 执行失败，返回码为: $return_code"
        exit 1  # 设置脚本返回码为1表示失败
    fi
done