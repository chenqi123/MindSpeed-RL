# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import json
from unittest.mock import patch
import pytest

from mindspeed_rl.utils.math_eval_toolkit.parser import (
    _fix_fracs,
    _fix_a_slash_b,
    _fix_sqrt,
    convert_word_number,
    strip_string,
    choice_answer_clean,
    find_box,
    clean_units,
    extract_answer,
    parse_ground_truth,
    parse_question,
    direct_answer_trigger_for_fewshot,
    unit_texts
)

from tests.test_tools.dist_test import DistributedTest


class TestParser(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_fix_fracs(self):
        # Test basic fracs fixing
        result = _fix_fracs("\\frac12")
        assert result == "\\frac12"
        
        # Test with multiple fracs
        result = _fix_fracs("\\frac12 + \\frac34")
        assert result == "\\frac12 + \\frac34"
        
        # Test with already correct fracs
        result = _fix_fracs("\\frac{1}{2}")
        assert result == "\\frac{1}{2}"

    def test_fix_a_slash_b(self):
        # Test basic a/b conversion
        result = _fix_a_slash_b("1/2")
        assert result == "\x0crac{1}{2}"
        
        # Test with non-integers
        result = _fix_a_slash_b("1.5/2")
        assert result == "1.5/2"
        
        # Test with sqrt
        result = _fix_a_slash_b("sqrt2/3")
        assert result == "\x0crac{sqrt2}{3}"

    def test_fix_sqrt(self):
        # Test sqrt fixing
        result = _fix_sqrt("\\sqrtx")
        assert result == "\\sqrt{x}"
        
        # Test with multiple sqrt
        result = _fix_sqrt("\\sqrtx + \\sqrty")
        assert result == "\\sqrt{x} + \\sqrt{y}"
        
        # Test with already correct sqrt
        result = _fix_sqrt("\\sqrt{x}")
        assert result == "\\sqrt{x}"

    def test_convert_word_number(self):
        # Test word to number conversion
        result = convert_word_number("twenty three")
        assert result == "23"
        
        # Test with invalid word
        result = convert_word_number("invalid")
        assert result == "invalid"
        
        # Test with empty string
        result = convert_word_number("")
        assert result == ""

    def test_strip_string(self):
        # Test basic string stripping
        result = strip_string("  hello world  ")
        assert result == "helloworld"
        
        # Test with special characters
        result = strip_string("x = 5, y = 10")
        assert "x=" in result
        assert "y=" in result
        
        # Test with fractions
        result = strip_string("\\frac{1}{2}")
        assert result == "\\frac{1}{2}"
        
        # Test with units
        result = strip_string("5 meters")
        assert "meters" not in result
        
        # Test with percentage
        result = strip_string("50%")
        assert "%" not in result

    def test_choice_answer_clean(self):
        # Test with direct answer trigger
        result = choice_answer_clean("The answer is A")
        assert result == "A"
        
        # Test with multiple triggers
        result = choice_answer_clean("choice is B. The answer is C")
        assert result == "C"
        
        # Test without trigger
        result = choice_answer_clean("Just some text")
        assert result == "Just some text"
        
        # Test with ICL
        result = choice_answer_clean("Explanation\n\nThe answer is D\n\nMore text")
        assert result == "D"

    def test_find_box(self):
        # Test with boxed expression
        result = find_box("The answer is \\boxed{5}")
        assert result == "5"
        
        # Test with inline boxed
        result = find_box("\\boxed{5}")
        assert result == "5"
        
        # Test without boxed
        result = find_box("Just some text")
        assert result == "Just some text"

    def test_clean_units(self):
        # Test with percentage
        result = clean_units("50%")
        assert result == "50/100"
        
        # Test with dollar sign
        result = clean_units("$5")
        assert result == "5"
        
        # Test with pi
        result = clean_units("2π")
        assert "3.14" in result
        
        # Test with temperature
        result = clean_units("25°C")
        assert "°C" not in result

    def test_extract_answer(self):
        # Test with boxed answer
        result = extract_answer("The answer is \\boxed{5}", "math")
        assert result == "5"
        
        # Test with final answer
        result = extract_answer("final answer is 5", "math")
        assert result == "5"
        
        # Test with choice question
        result = extract_answer("The answer is A", "mmlu_stem")
        assert result == "A"
        
        # Test with Chinese answer
        result = extract_answer("答案是 5", "math")
        assert result == "5"
        
        # Test with last number
        result = extract_answer("The numbers are 1, 2, 3", "math")
        assert result == "3"
        
        # Test with empty string
        result = extract_answer("", "math")
        assert result == ""

    def test_parse_ground_truth(self):
        # Test with math dataset
        example = {"solution": "\\boxed{5}"}
        gt_cot, gt_ans = parse_ground_truth(example, "math")
        assert gt_ans == "5"
        
        # Test with gsm8k dataset
        example = {"answer": "Explanation #### 5"}
        gt_cot, gt_ans = parse_ground_truth(example, "gsm8k")
        assert gt_ans == "5"
        
        # Test with mmlu_stem dataset
        example = {"answer": 0, "choices": ["A", "B", "C", "D"]}
        gt_cot, gt_ans = parse_ground_truth(example, "mmlu_stem")
        assert gt_ans == "A"
        
        # Test with tabmwp dataset
        example = {
            "ans_type": "integer_number", 
            "answer": "5", 
            "solution": "Explanation"
        }
        gt_cot, gt_ans = parse_ground_truth(example, "tabmwp")
        assert gt_ans == '5'
        
        # Test with carp_en dataset (should not strip)
        example = {"answer": "5 meters", "steps": "Explanation"}
        gt_cot, gt_ans = parse_ground_truth(example, "carp_en")
        assert gt_ans == "5 meters"

    def test_parse_question(self):
        # Test with asdiv dataset
        example = {"body": "Body text", "question": "Question text", "formula": "1+1", "answer": "2"}
        result = parse_question(example, "asdiv")
        assert "Body text" in result
        assert "Question text" in result
        
        # Test with mmlu_stem dataset
        example = {
            "question": "What is the answer?",
            "choices": ["Option 1", "Option 2", "Option 3", "Option 4"],
            "answer": 0
        }
        result = parse_question(example, "mmlu_stem")
        assert "What is the answer?" in result
        assert "(A) Option 1" in result
        assert "(D) Option 4" in result
        
        # Test with tabmwp dataset
        example = {
            "table_title": "Table Title",
            "table": "| Col1 | Col2 |\n|------|------|\n| Val1 | Val2 |",
            "question": "What is the value?",
            "choices": ["A", "B", "C"],
            "ans_type": "integer_number",
            "answer": "5",
            "solution": "any"
        }
        result = parse_question(example, "tabmwp")
        assert "Table Title" in result
        assert "table" in result.lower()
        assert "What is the value?" in result
        assert "options" in result.lower()

    def test_parse_question_with_yes_no(self):
        # Test with yes/no ground truth for gsm8k
        example = {
            "question": "Is this true?",
            "answer": "Explanation #### yes"
        }
        result = parse_question(example, "gsm8k")
        assert "Is this true?" in result
        assert "(Yes or No)" in result
        
        # Test with true/false ground truth for other dataset
        example = {
            "question": "Is this true?",
            "answer": "true",
            "solution": "any"
        }
        result = parse_question(example, "math")
        assert "Is this true?" in result
