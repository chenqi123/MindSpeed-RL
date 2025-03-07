# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
import logging
import os
import socket
from abc import ABC
from typing import List

import torch
import ray

try:
    from mindspeed_llm import megatron_adaptor


    def dummy_compile(*compile_args, **compile_kwargs):
        def decorate(fn):
            def wrapper(*args, **kwargs):
                return fn(*args, **kwargs)

            return wrapper

        return decorate


    torch.compile = dummy_compile
except ImportError:
    from mindspeed_rl.utils.loggers import Loggers

    Loggers().logger.warning('mindspeed_llm is not installed.')

from megatron.training import get_args, get_timers
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core import parallel_state as mpu

from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.config_cls.vllm_config import vLLMConfig
from mindspeed_rl.trainer.utils.initialize import initialize_megatron
from mindspeed_rl.utils.utils import trans_batch_to_dataload

logger = logging.getLogger(__name__)


class DistributedTorchWorker:
    def __init__(self):
        self._world_size = os.environ.get("WORLD_SIZE", 1)
        self._rank = os.environ.get("RANK", 0)
        self._local_rank = int(ray.get_runtime_context().get_accelerator_ids()["NPU"][0])
        if os.environ.get("MASTER_ADDR", 0) == "localhost":
            self._master_addr = self._get_current_node_ip()
            self._master_port = self._get_free_port()
            os.environ["MASTER_ADDR"] = self._master_addr
            os.environ["MASTER_PORT"] = str(self._master_port)
        else:
            self._master_addr = os.environ.get("MASTER_ADDR")
            self._master_port = os.environ.get("MASTER_PORT")
        os.environ["LOCAL_RANK"] = str(self._local_rank)
        print(f"worker init begin, rank: {self._rank}, world_size: {self._world_size}, "
              f"local rank: {self._local_rank}, "
              f"master_addr: {self._master_addr}, master_port: {self._master_port}")

    @property
    def world_size(self):
        return self._world_size

    @property
    def rank(self):
        return self._rank

    @staticmethod
    def _get_current_node_ip():
        return socket.gethostbyname(socket.gethostname())

    @staticmethod
    def _get_free_port():
        with socket.socket() as sock:
            sock.bind(("", 0))
            return sock.getsockname()[1]

    def get_master_addr_port(self):
        return self._master_addr, self._master_port


class BaseWorker(DistributedTorchWorker, ABC):
    """基类，封装通用逻辑但保留子类接口和装饰器"""

    def __init__(self,
                 megatron_config: MegatronConfig = None,
                 rl_config: RLConfig = None,
                 generate_config: vLLMConfig = None,
                 model_provider=None,
                 **kwargs):
        super().__init__()
        os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
        self.rl_config = rl_config
        self.megatron_config = megatron_config
        self.generate_config = generate_config
        self.model_provider = model_provider
        self.megatron_config.update(kwargs)
        self.setup_distributed_rank()
        self.args = get_args()
        self.timers = get_timers()
        self.forward_backward_func = get_forward_backward_func()
        self.inference_model = None
        self.sharding_manager = None
        self.hybrid_engine = None
        self.opt_param_scheduler = None
        self.optimizer = None
        self.model_type = None
        self.model = None
        self._rb = None

    def setup_distributed_rank(self):
        print("getenv RANK        : ", os.getenv("RANK"))
        print("getenv WORLD_SIZE  : ", os.getenv("WORLD_SIZE"))
        print("getenv LOCAL_RANK  : ", os.getenv("LOCAL_RANK"))
        print("getenv MASTER_ADDR : ", os.getenv("MASTER_ADDR"))
        print("getenv MASTER_PORT : ", os.getenv("MASTER_PORT"))
        print("ray alloc NPU ID   : ", int(ray.get_runtime_context().get_accelerator_ids()["NPU"][0]))
        initialize_megatron(config=self.megatron_config)

    def initialize(self):
        """
        Initialize models. These models perform actual training and inference operations. For details,
        see BaseTrainingEngine and BaseInferEngine.
        """
        raise NotImplementedError("This method should be implemented by subclasses")

    def init_replay_buffer(self, rb):
        raise NotImplementedError("This method should be implemented by subclasses")

    @property
    def rb(self):
        """
        worker需要设置rb（数据队列）后才可以使用，这里添加判断
        """
        if self._rb is None:
            raise ValueError("Replay Buffer is none,initialize first")
        return self._rb

    @rb.setter
    def rb(self, value):
        self._rb = value

    def empty_cache(self):
        """GPU 缓存清理（可被子类重写）"""
        torch.cuda.empty_cache()

    def save_checkpoint(self, iteration: int):
        raise NotImplementedError("This method should be implemented by subclasses")

    def get_iteration(self) -> int:
        raise NotImplementedError("This method should be implemented by subclasses")

    def get_consumed_train_samples(self) -> int:
        raise NotImplementedError("This method should be implemented by subclasses")

    def dispatch_replay_buffer_data(self, experience_consumer_stage, experience_colums, experience_count):
        if mpu.get_pipeline_model_parallel_rank() == 0 and mpu.get_tensor_model_parallel_rank() == 0:

            batch_data, index = ray.get(self.rb.get_experience.remote(experience_consumer_stage, experience_colums,
                                                                      experience_count, pad_id=128009))
            if not index:  # 判断是否取出数据，未取出数据为-1
                index = [-1] * experience_count

            index = torch.tensor(index).cuda()
        else:
            index = torch.empty(experience_count, device=torch.cuda.current_device(), dtype=torch.int64)
            experience_shape, experience_dtype = ray.get(
                self.rb.get_experience_data_size_dtype.remote(experience_colums))
            if experience_shape and experience_dtype:
                batch_data = {
                    key: torch.empty(experience_count, experience_shape[key], device=torch.cuda.current_device(),
                                     dtype=experience_dtype[key]) for key in experience_colums}

        if mpu.get_pipeline_model_parallel_rank() == 0:
            torch.distributed.broadcast(
                index, mpu.get_tensor_model_parallel_src_rank(), group=mpu.get_tensor_model_parallel_group()
            )
            if index[0].item() != -1:
                for key in experience_colums:
                    torch.distributed.broadcast(
                        batch_data[key].cuda(), mpu.get_tensor_model_parallel_src_rank(),
                        group=mpu.get_tensor_model_parallel_group()
                    )

                data_loader = trans_batch_to_dataload(batch_data, experience_count)  # experience_count
                index = index.cpu().numpy().tolist()
                return data_loader, index
        return None, None

    def collect_replay_buffer_data(self, output, index):
        if mpu.get_tensor_model_parallel_rank() == 0:
            output = {key: value.cpu() if not isinstance(value, List) else value for key, value in output.items()}
            self.rb.put_experience.remote(data_dict=output, indexes=index, num_responses=2)
