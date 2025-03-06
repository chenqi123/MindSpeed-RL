# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
import unittest
import logging


from mindspeed_rl.utils.math_eval_toolkit.parser import _test_extract_answer


class TestLogger(unittest.TestCase):
    def setUp(self):

    def test_log_format(self):
        """测试日志格式"""
        _test_extract_answer()

#python -m unittest ut_logger.py
