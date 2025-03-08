# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import os
import socket
import ray


# we assume that in each WorkerGroup, there is a Master Worker
class Worker:
    def __init__(self):
        self._world_size = os.environ.get("WORLD_SIZE", 1)
        self._rank = os.environ.get("RANK", 0)
        self._local_rank = int(ray.get_runtime_context().get_accelerator_ids()["NPU"][0])
        os.environ["LOCAL_RANK"] = str(self._local_rank)
        if os.environ.get("MASTER_ADDR", 0) == "localhost":
            self._master_addr = self._get_current_node_ip()
            self._master_port = self._get_free_port()
            os.environ["MASTER_ADDR"] = self._master_addr
            os.environ["MASTER_PORT"] = str(self._master_port)
        else:
            self._master_addr = os.environ.get("MASTER_ADDR")
            self._master_port = os.environ.get("MASTER_PORT")
        print(f"worker init begin, rank: {self._rank}, world_size: {self._world_size}, "
              f"local rank: {self._local_rank}, "
              f"master_addr: {self._master_addr}, master_port: {self._master_port}")

    def get_master_addr_port(self):
        return self._master_addr, self._master_port

    @staticmethod
    def _get_current_node_ip():
        ray_node_ip_address = ray._private.services.get_node_ip_address().strip("[]")
        print(f"get ray node ip address: {ray_node_ip_address}")
        return ray_node_ip_address

    @staticmethod
    def _get_free_port():
        with socket.socket() as sock:
            sock.bind(("", 0))
            ray_node_ip_port = sock.getsockname()[1]
            print(f"get ray node ip port: {ray_node_ip_port}")
            return ray_node_ip_port
