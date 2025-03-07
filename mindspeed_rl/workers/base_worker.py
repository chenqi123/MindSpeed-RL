# Copyright (c) 2025, HUAWEI CORPORATION.  All rights reserved.
import logging
import os
import socket
from abc import ABC
from types import ModuleType

import torch
import ray
from typing import List, Callable

try:
    from mindspeed_rl.utils import megatron_adaptor

except ImportError:
    from mindspeed_rl.utils.loggers import Loggers

    Loggers().logger.warning('megatron_adaptor is failed to import.')

from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.config_cls.rl_config import RLConfig
from mindspeed_rl.config_cls.vllm_config import vLLMConfig
from mindspeed_rl.utils.utils import (set_parallel_state,
                                      trans_batch_to_dataload,
                                      get_pipeline_model_parallel_rank,
                                      get_pipeline_model_parallel_src_rank,
                                      get_pipeline_model_parallel_group,
                                      is_pipeline_last_stage,
                                      get_tensor_model_parallel_group,
                                      get_tensor_model_parallel_rank,
                                      get_tensor_model_parallel_src_rank
                                      )

logger = logging.getLogger(__name__)


class Worker:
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
        logger.info(f"worker init begin, rank: {self._rank}, world_size: {self._world_size}, "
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


class BaseWorker(Worker, ABC):
    """基类，封装通用逻辑但保留子类接口和装饰器"""

    def __init__(
            self,
            megatron_config: MegatronConfig = None,
            rl_config: RLConfig = None,
            generate_config: vLLMConfig = None,
            model_provider: Callable = None,
            initialize_func: Callable = None,
            parallel_state: ModuleType = None,
            get_model: Callable = None,
            get_megatron_optimizer: Callable = None,
            get_optimizer_param_scheduler: Callable = None,
            load_checkpoint: Callable = None,
            save_checkpoint: Callable = None,
            get_args: Callable = None,
            get_tokenizer: Callable = None,
            get_forward_backward_func: Callable = None,
            **kwargs
    ):
        super().__init__()
        os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
        self.rl_config = rl_config
        self.megatron_config = megatron_config
        self.generate_config = generate_config
        self.model_provider = model_provider
        self.initialize_func = initialize_func
        self.parallel_state = parallel_state
        set_parallel_state(self.parallel_state)
        self.get_model = get_model
        self.get_megatron_optimizer = get_megatron_optimizer
        self.get_optimizer_param_scheduler = get_optimizer_param_scheduler
        self._load_checkpoint = load_checkpoint
        self._save_checkpoint = save_checkpoint
        self.get_args = get_args
        self.get_tokenizer = get_tokenizer
        self.get_forward_backward_func = get_forward_backward_func
        self.megatron_config.update(kwargs)
        self.inference_model = None
        self.sharding_manager = None
        self.hybrid_engine = None
        self.opt_param_scheduler = None
        self.optimizer = None
        self.model_type = None
        self.model = None
        self.rb = None
        self.args = None

    def setup_distributed_rank(self):
        logger.info("getenv RANK        : ", os.getenv("RANK"))
        logger.info("getenv WORLD_SIZE  : ", os.getenv("WORLD_SIZE"))
        logger.info("getenv LOCAL_RANK  : ", os.getenv("LOCAL_RANK"))
        logger.info("getenv MASTER_ADDR : ", os.getenv("MASTER_ADDR"))
        logger.info("getenv MASTER_PORT : ", os.getenv("MASTER_PORT"))
        logger.info("ray alloc NPU ID   : ", int(ray.get_runtime_context().get_accelerator_ids()["NPU"][0]))
        self.initialize_func(config=self.megatron_config)
        self.args = self.get_args()
        self.forward_backward_func = self.get_forward_backward_func()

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

    def dispatch_replay_buffer_data(self, experience_consumer_stage,
                                    experience_colums, experience_count, n_samples_per_prompt=1, tp_size=1,
                                    use_vllm=False):
        tokenizer = self.get_tokenizer()
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id else tokenizer.eos_token_id

        batch_data = {}
        # make sure that all ranks in tp/pp group enter dispatch_replay_buffer_data,
        # in case of rank0 get_experience before other ranks judge rb.all_consumed
        torch.distributed.barrier(group=get_tensor_model_parallel_group(self.parallel_state, use_vllm))
        torch.distributed.barrier(group=get_pipeline_model_parallel_group(self.parallel_state, use_vllm))
        if get_tensor_model_parallel_rank(self.parallel_state, use_vllm) == 0 and \
                get_pipeline_model_parallel_rank(self.parallel_state, use_vllm) == 0:
            batch_data, index = ray.get(self.rb.get_experience.remote(experience_consumer_stage, experience_colums,
                                                                      experience_count, pad_id=pad_id,
                                                                      multiple=tp_size))  # cpu数据
            if not index:  # 判断是否取出数据，未取出数据为-1
                index = [-1] * experience_count

            index = torch.tensor(index).cuda()
        else:
            index = torch.empty(experience_count, device=torch.cuda.current_device(), dtype=torch.int64)

        #  # 传输index, 并判断是否取出了数据
        torch.distributed.broadcast(
            index, get_tensor_model_parallel_src_rank(self.parallel_state, use_vllm),
            group=get_tensor_model_parallel_group(self.parallel_state, use_vllm)
        )
        torch.distributed.broadcast(
            index, get_pipeline_model_parallel_src_rank(self.parallel_state, use_vllm),
            group=get_pipeline_model_parallel_group(self.parallel_state, use_vllm)
        )

        if index[0].item() == -1:
            return None, None

        for key in experience_colums:
            if get_tensor_model_parallel_rank(self.parallel_state, use_vllm) == 0 and \
                    get_pipeline_model_parallel_rank(self.parallel_state, use_vllm) == 0:
                batch_data_shape = torch.tensor(batch_data[key].shape,
                                                dtype=torch.int64, device=torch.cuda.current_device())

                if batch_data[key].dtype == torch.int64:
                    batch_data_dtype = torch.tensor(1,
                                                    dtype=torch.int64, device=torch.cuda.current_device())
                else:
                    batch_data_dtype = torch.tensor(2,
                                                    dtype=torch.int64, device=torch.cuda.current_device())
            else:
                batch_data_shape = torch.empty(2, device=torch.cuda.current_device(), dtype=torch.int64)
                batch_data_dtype = torch.empty(1, device=torch.cuda.current_device(), dtype=torch.int64)

            # 传输tensor数据形状和类型
            torch.distributed.broadcast(
                batch_data_shape, get_tensor_model_parallel_src_rank(self.parallel_state, use_vllm),
                group=get_tensor_model_parallel_group(self.parallel_state, use_vllm)
            )
            torch.distributed.broadcast(
                batch_data_dtype, get_tensor_model_parallel_src_rank(self.parallel_state, use_vllm),
                group=get_tensor_model_parallel_group(self.parallel_state, use_vllm)
            )
            torch.distributed.broadcast(
                batch_data_shape, get_pipeline_model_parallel_src_rank(self.parallel_state, use_vllm),
                group=get_pipeline_model_parallel_group(self.parallel_state, use_vllm)
            )
            torch.distributed.broadcast(
                batch_data_dtype, get_pipeline_model_parallel_src_rank(self.parallel_state, use_vllm),
                group=get_pipeline_model_parallel_group(self.parallel_state, use_vllm)
            )

            if get_tensor_model_parallel_rank(self.parallel_state, use_vllm) != 0 or \
                    get_pipeline_model_parallel_rank(self.parallel_state, use_vllm) != 0:
                if batch_data_dtype == 1:
                    batch_data[key] = torch.empty(batch_data_shape[0], batch_data_shape[1],
                                                  device=torch.cuda.current_device(),
                                                  dtype=torch.int64)
                else:
                    batch_data[key] = torch.empty(batch_data_shape[0], batch_data_shape[1],
                                                  device=torch.cuda.current_device(),
                                                  dtype=torch.float32)

            # 传输tensor数据
            torch.distributed.broadcast(
                batch_data[key].cuda(), get_tensor_model_parallel_src_rank(self.parallel_state, use_vllm),
                group=get_tensor_model_parallel_group(self.parallel_state, use_vllm)
            )
            torch.distributed.broadcast(
                batch_data[key].cuda(), get_pipeline_model_parallel_src_rank(self.parallel_state, use_vllm),
                group=get_pipeline_model_parallel_group(self.parallel_state, use_vllm)
            )
        data_loader = trans_batch_to_dataload(batch_data, experience_count * n_samples_per_prompt)  # experience_count
        index = index.cpu().numpy().tolist()
        return data_loader, index

    def collect_replay_buffer_data(self, output, index, n_samples_per_prompt=1, use_vllm=False):
        if is_pipeline_last_stage(self.parallel_state, use_vllm) and get_tensor_model_parallel_rank(self.parallel_state,
                                                                                                    use_vllm) == 0:
            output = {key: value.cpu() if not isinstance(value, List) else value for key, value in output.items()}
            self.rb.put_experience.remote(data_dict=output, indexes=index, num_responses=n_samples_per_prompt)

    def truncate_rows(self, tensor, index_tensor):
        """
        tensor: 二维 Tensor，形状为 (mbs, seq_len)
        index_tensor: 二维 Tensor，形状为 (mbs, 1)，表示每一行截断的位置
        """
        mbs, seq_len = tensor.shape
        truncated_tensors = []

        for i in range(mbs):
            # 获取当前行的截断索引
            trunc_idx = index_tensor[i].item()
            # 截断当前行
            truncated_row = tensor[i, :trunc_idx].cpu()
            # 将截断后的行添加到列表中
            truncated_tensors.append(truncated_row)

        return truncated_tensors
