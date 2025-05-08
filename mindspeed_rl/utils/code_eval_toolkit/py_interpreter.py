import time
from typing import Dict, List

from .code_interpreter import CodeInterpreter
from .process_util import ProcessUtil

PARALLEL_EXECUTE_NUM = 10


# Copied from codehub: CodeGeneration_and_ExecutionVerify:check/src/eval_python.py
class PyInterpreter(CodeInterpreter):
    def __init__(self, code: str, test_cases: List[Dict], code_type: str, timeout_ms: int, data_struct: str = "",
                 complete: str = ""):
        super(PyInterpreter, self).__init__("python", code, test_cases, code_type, timeout_ms, data_struct, complete)

    def run(self) -> Dict:
        if len(self.test_cases) == 0:
            return self.result

        # 做测试用例执行
        def thread_run(test_case: Dict):
            start_time = time.time()
            assert self.code_type.lower() == "acm"
            mem_limit_code = f"""
import resource
resource.setrlimit(resource.RLIMIT_AS, ({self.memory}, {self.memory}))
"""
            r = ProcessUtil.run(["python3", "-c", mem_limit_code + self.code],
                                timeout_ms=self.timeout_ms, input_data=test_case.get("input"))
            compilation_duration = 0
            run_duration = time.time() - start_time
            return r.is_timeout, r.stdout, r.stderr, r.exit_code, compilation_duration, run_duration

        return self.parallel_run(thread_run)
