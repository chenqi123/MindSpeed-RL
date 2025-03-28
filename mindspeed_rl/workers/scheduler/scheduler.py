import ray

import mindspore as ms
from mindspore import mint

from mindspeed_rl.workers.base_worker import BaseRayWorker as Worker


@ray.remote
class WorkerGroupScheduler(Worker):
    def __init__(self):
        self.success = False
        if not ms.communication._comm_helper._is_initialized():
            mint.distributed.init_process_group(
                backend="hccl"
            )
            self.success = True

    def get_status(self):
        return self.success


def create_worker_group_scheduler(name, world_size, ms_sched_host, ms_sched_port):
    env_vars: dict[str, str] = {
        "MS_ROLE": "MS_SCHED",
        "MS_SCHED_HOST": str(ms_sched_host),
        "MS_SCHED_PORT": str(ms_sched_port),
        "MS_WORKER_NUM": str(world_size),
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1",
        'WORLD_SIZE': str(world_size),
        'WG_BACKEND': 'ray',
    }

    options = {'runtime_env': {'env_vars': env_vars}, 'name': name}
    return WorkerGroupScheduler.options(**options).remote()