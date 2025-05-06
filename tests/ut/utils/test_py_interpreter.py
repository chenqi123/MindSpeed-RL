import pytest

from mindspeed_rl.utils.code_eval_toolkit import InterpreterFactory


class TestPyExecutor:
    @pytest.mark.parametrize("code, compile_result", [
        ("""
print("hello world")
""", "success"),
        ("""
print("SyntaxError
""", "fail")
    ])
    def test_compile_only(self, code, compile_result):
        executor = InterpreterFactory().create("python", code, test_cases=[], code_type="acm", timeout_ms=10000)
        result = executor.run()
        if len(result["testcase_results"]) != 0:
            raise ValueError(f"testcase_results[{len(result['testcase_results'])}] != 0")
        if result["compile"] != compile_result:
            raise ValueError(f"compile[{result['compile']}] != compile_result[{compile_result}]")

    def test_multiple_input(self):
        code = """
import time
import sys

for line in sys.stdin:
    print(line)
"""
        test_cases = []
        for i in range(15):
            test_cases.append({
                "input": f"Hello world " + str(i),
                "output": f"Hello world " + str(i)
            })
        executor = InterpreterFactory().create("python", code, test_cases=test_cases, code_type="acm",
                                               timeout_ms=100000)
        result = executor.run()
        if result["compile"] != "success":
            raise ValueError(f"compile[{result['compile']}] != success")
        tc_results = result["testcase_results"]
        for i in range(len(test_cases)):
            assert tc_results[i]["run_output"] == test_cases[i]["output"]

    def test_partial_failure_case(self):
        code = """
import time

duration = input()
duration = int(duration)
time.sleep(duration)
"""
        test_cases = [
            {
                "input": "1",
                "output": ""
            },
            {
                "input": "xy",
                "output": False
            }
        ]
        executor = InterpreterFactory().create("python", code, test_cases=test_cases, code_type="acm", timeout_ms=4000)
        result = executor.run()
        if result["compile"] != "success":
            raise ValueError(f"compile[{result['compile']}] != success")
        tc_results = result["testcase_results"]
        assert tc_results[0]["run_output"] == test_cases[0]["output"]
        assert tc_results[1]["run_result"] == False

    def test_mem_limit(self):
        code = """
huge_mem = "*" * 1024 * 1024 * 1024 * 1024
print("hello")
"""
        test_cases = [
            {
                "input": "1",
                "output": ""
            },
            {
                "input": "xy",
                "output": False
            }
        ]
        executor = InterpreterFactory().create("python", code, test_cases=test_cases, code_type="acm",
                                               timeout_ms=100000)
        result = executor.run()
        tc_results = result["testcase_results"]
        assert tc_results[0]["run_result"] == False
        assert tc_results[1]["run_result"] == False
