# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.



from mindspeed_rl.utils.math_eval_toolkit.parser import _test_extract_answer
from tests.test_tools.dist_test import DistributedTest


class TestLogger(DistributedTest):

    def test_log_format(self):
        """测试日志格式"""
        _test_extract_answer()

#python -m unittest ut_logger.py
