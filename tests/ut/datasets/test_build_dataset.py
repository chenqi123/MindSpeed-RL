# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest

from mindspeed_rl.datasets.build_dataset import (
    get_train_valid_test_split_
)
from tests.test_tools.dist_test import DistributedTest


class TestBuildDataset(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_get_train_valid_test_split_(self):
        splits = get_train_valid_test_split_("80,10,10", 100)
        assert splits == [0, 80, 90, 100]
        
        splits = get_train_valid_test_split_("80/10/10", 100)
        assert splits == [0, 80, 90, 100]
        
        splits = get_train_valid_test_split_("100", 100)
        assert splits == [0, 100, 100, 100]
        
        splits = get_train_valid_test_split_("70,30", 100)
        assert splits == [0, 70, 100, 100]
        
        with pytest.raises(ValueError):
            get_train_valid_test_split_("0,0,0", 100)
