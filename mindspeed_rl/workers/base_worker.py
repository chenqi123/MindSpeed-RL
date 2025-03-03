# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
import logging
import os
from abc import ABC

import torch
import ray
from typing import Dict, List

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
from mindspeed_rl.workers.scheduler.worker import Worker

logger = logging.getLogger(__name__)


class BaseWorker(Worker, ABC):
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
        self.rb = None

    def setup_distributed_rank(self):
        print("getenv RANK        : ", os.getenv("RANK"))
        print("getenv WORLD_SIZE  : ", os.getenv("WORLD_SIZE"))
        print("getenv LOCAL_RANK  : ", os.getenv("LOCAL_RANK"))
        print("getenv MASTER_ADDR : ", os.getenv("MASTER_ADDR"))
        print("getenv MASTER_PORT : ", os.getenv("MASTER_PORT"))
        print("ray alloc NPU ID   : ", int(ray.get_runtime_context().get_accelerator_ids()["NPU"][0]))
        initialize_megatron(config=self.megatron_config)

    def initialize(self):
        pass

    def init_replay_buffer(self, rb):
        pass

    def empty_cache(self):
        """GPU 缓存清理（可被子类重写）"""
        torch.cuda.empty_cache()

    def save_checkpoint(self, iteration: int):
        pass

    def get_iteration(self) -> int:
        pass

    def get_consumed_train_samples(self) -> int:
        pass

    # TODO 针对可靠性场景: 消费中断，怎么恢复？ 方式： 重置消费位？？？？
    def dispatch_replay_buffer_data(self, experience_consumer_stage, experience_colums, experience_count):
        if mpu.get_pipeline_model_parallel_rank() == 0 and mpu.get_tensor_model_parallel_rank() == 0:

            batch_data, index = ray.get(self.rb.get_experience.remote(experience_consumer_stage, experience_colums,
                                                                      experience_count, pad_id=128009))  # cpu数据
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
            output = {key: value.cpu() if not isinstance(value, List) else value for key, value in output.items() }
            self.rb.put_experience.remote(data_dict=output, indexes=index, num_responses=2)
