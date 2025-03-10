# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import os
import pytest
import ipaddress

from tests.test_tools.dist_test import DistributedTest
from unittest.mock import patch, MagicMock

import mindspeed_rl
from mindspeed_rl.workers.scheduler.worker import RayBaseWorker

def is_valid_ipv4_address(ip_str):
    try:
        ip = ipaddress.ip_address(ip_str)
        return isinstance(ip, ipaddress.IPv4Address)
    except ValueError:
        return False


@pytest.fixture
def setup_teardown_worker(request):
    self = request.instance
    mindspeed_rl.workers.scheduler.worker.ray.get_runtime_context = \
        MagicMock(return_value=MagicMock(return_value=0))
    os.environ["WORLD_SIZE"] = "2"
    os.environ["RANK"] = "0"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "0"
    self.master_worker = RayBaseWorker()

    mindspeed_rl.workers.scheduler.worker.ray.get_runtime_context = \
        MagicMock(return_value=MagicMock(return_value=1))
    os.environ["WORLD_SIZE"] = "2"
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
        assert self.master_worker._master_addr != 'localhost'
        assert is_valid_ipv4_address(self.master_worker._master_addr) == True
        assert self.master_worker._master_port != '0'
        assert self.master_worker._rank == '0'
        assert self.master_worker._world_size == '2'
        assert self.normal_worker._master_addr == '127.0.0.1'
        assert self.normal_worker._master_port == '10000'
        assert self.normal_worker._rank == '1'
        assert self.normal_worker._world_size == '2'

    def test_master_port(self):
        master_addr, master_port = self.master_worker.get_master_addr_port()
        assert master_addr == self.master_worker._master_addr
        assert master_port == self.master_worker._master_port
        normal_addr, normal_port = self.normal_worker.get_master_addr_port()
        assert normal_addr == self.normal_worker._master_addr
        assert normal_port == self.normal_worker._master_port

    def test_get_current_node_ip(self):
        get_node_ip = self.master_worker._get_current_node_ip()
        assert get_node_ip == self.master_worker._master_addr

    def test_get_free_port(self):
        get_node_port = self.master_worker._get_free_port()
        assert get_node_port != self.master_worker._master_port
        assert get_node_port != 0
