# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import os
import pytest

from tests.test_tools.dist_test import DistributedTest
from unittest.mock import patch

from mindspeed_rl.workers.scheduler.worker import RayBaseWorker

@pytest.fixture
@patch.object(RayBaseWorker, 'get_master_addr_port', return_value=('127.0.0.1', 10000))
def setup_teardown_worker(request):
    self = request.instance
    os.environ["WORLD_SIZE"] = "2"
    os.environ["RANK"] = "0"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "0"
    self.master_worker = RayBaseWorker()
    os.environ["WORLD_SIZE"] = "4"
    os.environ["RANK"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "10000"
    self.normal_worker = RayBaseWorker()
    yield
    del self.master_worker
    del self.normal_worker

@pytest.mark.usefixtures("setup_teardown_worker")
class TestRayBaseWorker(DistributedTest):
    def test_init(self):
        assert self.master_worker._master_addr == '127.0.0.1'
        assert self.master_worker._master_port == 10000
        assert self.master_worker._rank == 0
        assert self.master_worker._world_size == 2
        assert self.master_worker._local_rank == 0
