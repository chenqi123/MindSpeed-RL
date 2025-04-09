import copy
from abc import ABC
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict

PARALLEL_EXECUTE_NUM = 10


class CodeInterpreter(ABC):
    def __init__(self, lang: str, code: str, test_cases: List[Dict], code_type: str, timeout_ms: int,
                 data_struct: str = "", complete=None):
        self.lang = lang
        self.code = code
        self.test_cases = test_cases
        self.code_type = code_type  # acm 或者 leetcode
        self.timeout_ms = timeout_ms
        self.data_struct = data_struct  # 数据结构
        self.complete = complete
        # 默认编译成功，无test case
        self.result = {"compile": "success", "testcase_results": []}
        self.memory = 16 * 1024 * 1024 * 1024
        self.nproc = 16 # not support yet

    '''
    Run code interpreter, should return dict as follows:
     {"compile": "success", "testcase_results": [
            {
                "run_output": "",
                "run_result": True
            }
        ]}
    '''

    def run(self) -> Dict:
        return self.result

    def parallel_run(self, thread_run):
        with ThreadPoolExecutor(max_workers=PARALLEL_EXECUTE_NUM) as executor:
            for j, future in enumerate(executor.map(thread_run, self.test_cases)):
                temp_test_case = copy.deepcopy(self.test_cases[j])
                is_timeout, stdout, stderr, exit_code, compilation_duration, run_duration = future
                temp_test_case["compilation_duration"] = compilation_duration
                temp_test_case["run_duration"] = run_duration
                if exit_code == 0:
                    # 如果退出码为0，说明程序正常结束，输出stdout。但这里run_result不一定为True，在后处理环节去判断
                    temp_test_case["run_output"] = stdout
                    if self.code_type.lower() == "leetcode":
                        temp_test_case["run_result"] = True
                else:
                    self.logger.debug(f"Run code error: exit_code: {exit_code}, is_timeout: {is_timeout}, stdout: {stdout}, stderr: {stderr}")
                    temp_test_case.update({"run_output": stderr, "run_result": False})
                    if is_timeout:
                        temp_test_case["run_output"] = "Timeout"
                self.test_cases[j] = temp_test_case
        self.result["testcase_results"] = self.test_cases
        return self.result
