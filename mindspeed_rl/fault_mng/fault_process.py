import os
import time
from datetime import datetime
from collections import Counter
from typing import Dict, Any
from functools import wraps

import ray
import grpc
from omegaconf import OmegaConf
from ray.util.state import api
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from mindspeed_rl import MegatronConfig
from mindspeed_rl.utils import Loggers
from mindspeed_rl.config_cls import RLConfig
from mindspeed_rl.fault_mng import cluster_fault_pb2
from mindspeed_rl.fault_mng import cluster_fault_pb2_grpc
from mindspeed_rl.utils.utils import get_model_iteration

logger = Loggers("fault_process")


class FaultClient:
    def __init__(self, channel, cluster_manager):
        self.stub = cluster_fault_pb2_grpc.FaultStub(channel)
        self.clusterMng = cluster_manager

    def register(self, job_id, role):
        """处理注册请求"""
        request = cluster_fault_pb2.ClientInfo(jobId=job_id, role=role)
        try:
            response = self.stub.Register(request)
            logger.info(f"注册响应: 状态码={response.code}, 信息={response.info}")
            return response
        except grpc.RpcError as e:
            logger.info(f"注册失败: {e.code()}: {e.details()}")
            return None

    def subscribe_fault_messages(self, job_id, role):
        """订阅故障信息流"""
        request = cluster_fault_pb2.ClientInfo(jobId=job_id, role=role)
        try:
            response_stream = self.stub.SubscribeFaultMsgSignal(request)
            for response in response_stream:
                self._process_fault_message(response)
        except grpc.RpcError as e:
            logger.info(f"订阅失败: {e.code()}: {e.details()}")

    def _process_fault_message(self, fault_msg):
        """处理接收到的故障消息"""
        logger.info(f"\n收到新的故障信号 (UUID: {fault_msg.uuid})")
        logger.info(f"作业ID: {fault_msg.jobId}")
        logger.info(f"信号类型: {fault_msg.signalType}")

        for node_info in fault_msg.nodeFaultInfo:
            logger.info(f"\n节点名称: {node_info.nodeName}")
            logger.info(f"节点IP: {node_info.nodeIP}")
            logger.info(f"序列号: {node_info.nodeSN}")
            logger.info(f"故障等级: {node_info.faultLevel}")
            if node_info.faultLevel in {"UnHealthy", "SubHealthy"}:
                logger.info(f"fault process, ray shutdown")
                # 准备错误报告
                error_info = {
                    "worker_id": 0,
                    "error": "fault error",
                    "timestamp": time.time(),
                    "node": ray.get_runtime_context().node_id
                }
                # 触发全局关闭
                ray.get(self.clusterMng.request_shutdown.remote(error_info))
                break
            for device in node_info.faultDevice:
                logger.info(f"\n设备ID: {device.deviceId}")
                logger.info(f"设备类型: {device.deviceType}")
                logger.info(f"故障代码: {', '.join(device.faultCodes)}")
                logger.info(f"故障等级: {device.faultLevel}")
                logger.info(f"故障类型: {', '.join(device.faultType)}")
                logger.info(f"可能原因: {', '.join(device.faultReason)}")


@ray.remote
class ClusterManager:
    """Ray集群管理器，支持全局关闭功能"""

    def __init__(self):
        # logger.info(f"ClusterManager on node: {ray.get_runtime_context().get_node_id()}")
        self.trigger = False

    def request_shutdown(self, error_info: Dict[str, Any]):
        self.trigger = True
        logger.info(f"!!! Critical error detected: {error_info}")
        return {"status": "received"}

    def should_terminate(self):
        return self.trigger


class RestartException(Exception):
    pass


# 节点状态检测
@ray.remote(num_cpus=1)
def monitor_nodes(cluster_manager, interval=5):
    last_state = {}
    while True:
        # idle_nodes = find_idle_nodes()
        # print("空闲节点列表:")
        # for node in idle_nodes:
        #     print(f"Node ID: {node['node_id']}, IP: {node['node_ip']}")

        # print(f"list nodes: {api.list_nodes()}", flush=True)
        # print(f"list workers: {api.list_workers()}", flush=True)
        # print(f"list jobs: {api.list_jobs()}", flush=True)
        # print(f"list actors: {api.list_actors()}", flush=True)
        # print(f"list objects: {api.list_objects()}", flush=True)
        # print(f"list tasks: {api.list_tasks()}", flush=True)

        node_ip_ids = {node.node_ip: node.node_id for node in api.list_nodes(raise_on_missing_output=False)}
        logger.info(f"node_ip_ids: {node_ip_ids}")
        worker_node_ids = [worker.node_id for worker in api.list_workers(raise_on_missing_output=False)]
        actor_node_ids = [actor.node_id for actor in api.list_actors(raise_on_missing_output=False)]
        task_node_ids = [task.node_id for task in api.list_tasks(raise_on_missing_output=False)]
        object_node_ids = [node_ip_ids[obj.ip] for obj in api.list_objects(raise_on_missing_output=False)]

        node_worker_nums = Counter(worker_node_ids)
        #print(f"worker nums: {node_worker_nums}", flush=True)

        node_actor_nums = Counter(actor_node_ids)
        #print(f"actor nums: {node_actor_nums}", flush=True)

        node_task_nums = Counter(task_node_ids)
        #print(f"task nums: {node_task_nums}", flush=True)

        node_object_nums = Counter(object_node_ids)
        #print(f"object nums: {node_object_nums}", flush=True)

        busy_nodes = set(node_worker_nums.keys()) | set(node_actor_nums.keys()) | set(node_task_nums.keys()) | set(
            node_object_nums.keys())

        extra_nodes = list(set(node_ip_ids.values()) - busy_nodes)
        logger.info(f"extra nodes: {extra_nodes}")

        #print(f"monitor_nodes on node: {ray.get_runtime_context().get_node_id()}", flush=True)
        current_nodes = {node["NodeID"]: node for node in ray.nodes()}

        # 1. 检测新节点加入
        new_nodes = set(current_nodes.keys()) - set(last_state.keys())
        for nid in new_nodes:
            logger.info(f"NODE JOINED: {nid} ({current_nodes[nid]['NodeManagerAddress']})")

        # 2. 检测节点离线
        dead_nodes = set(last_state.keys()) - set(current_nodes.keys())
        for nid in dead_nodes:
            logger.info(f"NODE VANISHED: {nid}")
            # todo： 冗余节点如何判断

        # 3. 检测状态变化
        for nid, node in current_nodes.items():
            prev = last_state.get(nid, {})

            # 节点从在线变为离线
            if prev.get("Alive", False) and not node["Alive"]:
                logger.info(f"NODE CRASHED: {nid}")
                if nid not in extra_nodes:
                    error_info = {
                        "worker_id": 0,
                        "error": "fault error",
                        "timestamp": time.time(),
                        "node": ray.get_runtime_context().get_node_id()
                    }
                    ray.get(cluster_manager.request_shutdown.remote(error_info))
                    break
            # 节点从离线恢复
            if not prev.get("Alive", True) and node["Alive"]:
                logger.info(f"NODE RECOVERED: {nid}")

            # 资源枯竭检测
            # if node["Alive"]:
            #     self.resource_exhaustion_check(node, prev)
        last_state = current_nodes
        time.sleep(interval)


@ray.remote(num_cpus=1)
def run_client(cluster_manager):
    # server_address = '10.100.114.192:8899'
    # 读取环境变量
    db_host = os.getenv("MINDX_SERVER_IP")
    port = "8899"
    server_address = f"{db_host}:{port}"
    logger.info(f"server_address {server_address}")
    job_id_name = os.getenv("MINDX_TASK_ID")
    logger.info(f"job_id_name {job_id_name}")
    # 创建gRPC通道
    with grpc.insecure_channel(server_address) as channel:
        client = FaultClient(channel, cluster_manager)

        # 示例注册
        registration = client.register(
            job_id=job_id_name,
            role="mindie-ms-controller"
        )

        if registration and registration.code == 0:
            # 订阅故障信息流
            logger.info("\n开始监听故障信息...")
            client.subscribe_fault_messages(
                job_id=job_id_name,
                role="mindie-ms-controller"
            )


def start_fault_processes():
    try:
        head_node_id = ray.get_runtime_context().get_node_id()
        head_node_strategy = NodeAffinitySchedulingStrategy(
            node_id=head_node_id,
            soft=False,
        )
        logger.info(f"Head Node ID: {head_node_id}")
        # 创建故障管理Actor
        cluster_manager = ClusterManager.options(scheduling_strategy=head_node_strategy).remote()
        # 硬件故障监测
        run_client.options(scheduling_strategy=head_node_strategy).remote(cluster_manager)
        # 节点心跳故障检测
        monitor_nodes.options(scheduling_strategy=head_node_strategy).remote(cluster_manager)  # todo: 节点执行shutdown

        return cluster_manager
    except ray.exceptions.RayActorError as e:
        logger.info(f"Get Ray ActorError {e}")
        raise RestartException("Shutdown Exception!")


def post_train_fault_process(train_ref, cluster_manager):
    while True:
        # logger.info(f"Trigger while on node: {ray.get_runtime_context().get_node_id()}")
        trigger = ray.get(cluster_manager.should_terminate.remote())
        # logger.info(f"[tmp log] trigger:{trigger}")
        if trigger:
            logger.info(f"trigger turn to True at {datetime.now()}")
            raise RestartException("Shutdown Exception!")
            # return -1
        # 检测任务是否完成
        try:
            ready_refs, _ = ray.wait([train_ref], num_returns=1, timeout=0.5)
            if ready_refs:  # 列表非空表示任务已完成
                result = ray.get(ready_refs[0])
                logger.info(f"train task finish successful{result}")
                return
                # return 0
        except (ray.exceptions.RayTaskError, ray.exceptions.ObjectLostError) as e:
            logger.info(f"train task failed: {e}")
            raise RestartException("Shutdown Exception!")
            # return -1
        # finally:
        #     return 0  ## todo: 验证断言场景异常
        time.sleep(1)


def rescheduling(fn):
    @wraps(fn)
    def wrapper(config):
        is_rescheduling = False
        rl_config = RLConfig(config.get("rl_config"))
        actor_config = MegatronConfig({**config.get("megatron_training"), **config.get("actor_config")},
                                      config.get('model'))
        if rl_config.enable_rescheduling:
            while True:
                try:
                    if is_rescheduling:
                        load_iteration = get_model_iteration(actor_config.load)
                        save_iteration = get_model_iteration(actor_config.save)
                        rescheduling_iteration = save_iteration if save_iteration else load_iteration

                        rescheduling_config = {
                            "actor_config": {
                                "load": actor_config.save if save_iteration else actor_config.load,
                                "no_load_optim": rescheduling_iteration < 2,
                                "no_load_rng": rescheduling_iteration < 2
                            }
                        }

                        config = OmegaConf.merge(config, rescheduling_config)
                    fn(config)
                    break
                except RestartException as e:
                    logger.info("shutdown in main")
                    ray.shutdown()
                    is_rescheduling = True
                except Exception as e:
                    logger.info(f"Get Trigger Exception: {e}, start to shutdown!")
        else:
            fn(config)

    return wrapper


def catch_except(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if self.cm:
            try:
                func(self, *args, **kwargs)
            except Exception as e:
                error_info = {
                    "worker_id": 0,
                    "error": f"{e}",
                    "timestamp": time.time(),
                    "node": ray.get_runtime_context().node_id
                }
                ray.get(self.cm.request_shutdown.remote(error_info))
        else:
            func(self, *args, **kwargs)

    return wrapper
