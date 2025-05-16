# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
# Copyright 2024 PRIME team and/or its affiliates.

import json
import traceback 
import concurrent.futures
from mindspeed_rl.utils.evaluation_utils.code_util.utils import check_correctness as apps_check_correctness


def evaluate_code(completion, test_cases):
    # 提取代码解决方案
    solution = completion.split('```python')[-1].split('```')[0].strip()
    
    try:
        # 解析测试用例
        if not isinstance(test_cases, dict):
            test_cases = json.loads(test_cases)
            
        # 预检查完整测试用例集
        try:
            res, metadata = apps_check_correctness(
                in_outs=test_cases,
                generation=solution,
                timeout=5,
                debug=False
            )
            if all(map(lambda x: x is True, res)):
                return True, dict(enumerate(metadata))[0]
        except Exception as e:
            res = None

        # 准备并行测试用例
        test_cases_list = [{
            "inputs": [inputs],
            "outputs": [outputs]
        } for inputs, outputs in zip(test_cases["inputs"], test_cases["outputs"])][:10]  # 保持前10个用例的限制

        # 并行处理函数
        def process_test_case(test_case, solution):
            try:
                res, metadata = apps_check_correctness(
                    in_outs=test_case,
                    generation=solution,
                    timeout=5,
                    debug=False
                )
                metadata = dict(enumerate(metadata))[0] if metadata else {}
            except Exception as e:
                return {"error": str(e), "test_case": test_case}
            
            return {
                "metadata": {
                    **metadata,
                    "test_case": {
                        "input": str(test_case["inputs"][0]),
                        "output": str(test_case["outputs"][0]),
                        "res": str(res)
                    }
                },
                "result": res
            }

        # 使用线程池并行执行
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = [executor.submit(process_test_case, tc, solution) for tc in test_cases_list]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]

        # 处理结果
        res_list = []
        metadata_list = []
        for result in results:
            if "error" in result:
                print(f"Error in test case: {result['error']}")
                continue
            res_list.extend(result["result"])
            metadata_list.append(result["metadata"])
        success = all(map(lambda x: x is True, res_list))
        return success, metadata_list

    except Exception as e:
        traceback.print_exc()
        return False, []

if __name__ == "__main__":
    pass