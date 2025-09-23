# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import re
import math
from unittest.mock import patch
import pytest

from mindspeed_rl.utils.math_eval_toolkit.grader import (
    choice_answer_clean_grader,
    parse_digits,
    is_digit,
    str_to_pmatrix,
    math_equal,
    numeric_equal,
    symbolic_equal,
    call_with_timeout
)

from tests.test_tools.dist_test import DistributedTest


class TestMathEvalGrader(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_choice_answer_clean_grader(self):
        # Test basic functionality
        assert choice_answer_clean_grader("A") == "A"
        assert choice_answer_clean_grader("B.") == "B"
        assert choice_answer_clean_grader("C/") == "C"
        assert choice_answer_clean_grader(" D ") == "D"
        
        # Test with text containing choice
        assert choice_answer_clean_grader("The answer is A") == "A"
        assert choice_answer_clean_grader("A and B but mostly C") == "C"
        
        # Test with invalid input
        assert choice_answer_clean_grader("XYZ") == "XYZ"
        assert choice_answer_clean_grader("") == ""

    def test_parse_digits(self):
        # Test basic number parsing
        assert parse_digits("123") == 123.0
        assert parse_digits("123.45") == 123.45
        assert parse_digits("-123.45") == -123.45
        
        # Test with commas
        assert parse_digits("1,000") == 1000.0
        assert parse_digits("1,000,000") == 1000000.0
        
        # Test percentage
        assert parse_digits("50%") == 0.5
        assert parse_digits("50\%") == 0.5
        
        # Test invalid cases
        assert parse_digits("abc") is None
        assert parse_digits("50%abc") is None

    def test_is_digit(self):
        # Test valid digits
        assert is_digit("123") is True
        assert is_digit("123.45") is True
        assert is_digit("50%") is True
        
        # Test invalid digits
        assert is_digit("abc") is False
        assert is_digit("123abc") is False

    def test_str_to_pmatrix(self):
        # Test basic conversion
        result = str_to_pmatrix("{1,2,3}")
        expected = r"\begin{pmatrix}1\2\3\end{pmatrix}"
        assert result == expected
        
        # Test with no matrix pattern
        result = str_to_pmatrix("no matrix here")
        assert result == ""

    def test_numeric_equal(self):
        # Test close numbers
        assert numeric_equal(1.0, 1.00001) is True
        assert numeric_equal(1.0, 1.1) is False
        
        # Test with tolerance
        assert numeric_equal(1.0, 1.0001) is True
        assert numeric_equal(1.0, 1.001) is False

    def test_symbolic_equal(self):
        # Test basic equality
        assert symbolic_equal("x + x", "2*x") is True
        assert symbolic_equal("x^2", "x*x") is True
        
        # Test inequality
        assert symbolic_equal("x + 1", "x + 2") is False
        
        # Test with different representations
        assert symbolic_equal("1/2", "0.5") is True
        
        # Test with LaTeX
        assert symbolic_equal(r"\frac{1}{2}", "0.5") is True

    def test_math_equal_basic(self):
        # Test exact string match
        assert math_equal("5", "5") is True
        assert math_equal("5.0", "5") is True
        
        # Test choice answers
        assert math_equal("A", "A") is True
        assert math_equal("The answer is A", "A") is True
        
        # Test percentage
        assert math_equal("50%", "0.5") is True
        assert math_equal("0.5", "50%") is True
        
        # Test numeric equality
        assert math_equal("1.00001", "1") is True
        assert math_equal("1.1", "1") is False

    def test_math_equal_matrix(self):
        # Test matrix equality
        matrix1 = r"\begin{pmatrix}1&2\\3&4\end{pmatrix}"
        matrix2 = r"\begin{pmatrix}1&2\\3&4\end{pmatrix}"
        assert math_equal(matrix1, matrix2) is True
        
        # Test different matrices
        matrix3 = r"\begin{pmatrix}1&2\\3&5\end{pmatrix}"
        assert math_equal(matrix1, matrix3) is False
        
        # Test with pmatrix conversion
        assert math_equal("{1,2,3}", r"\begin{pmatrix}1\\2\\3\end{pmatrix}") is False

    def test_math_equal_equations(self):
        # Test equation equality
        assert math_equal("x = 5", "x = 5") is True
        assert math_equal("x = 5", "5 = x") is True
        
        # Test equation simplification
        assert math_equal("x + x = 10", "2*x = 10") is True
        
        # Test only right side of equation
        assert math_equal("5", "x = 5") is True
        assert math_equal("x = 5", "5") is True

    def test_math_equal_with_timeout(self):
        # Test with timeout enabled
        assert math_equal("x + x", "2*x", timeout=True) is True
        assert math_equal("x + 1", "x + 2", timeout=True) is False

    def test_call_with_timeout(self):
        # Test normal function completion
        def simple_func(x, output_queue):
            output_queue.put(x * 2)
        
        result = call_with_timeout(simple_func, 5, timeout=1)
        assert result == 10
        
        # Test timeout
        def long_running_func(output_queue):
            import time
            time.sleep(2)  # Sleep longer than timeout
            output_queue.put("done")
        
        result = call_with_timeout(long_running_func, timeout=1)
        assert result is False
