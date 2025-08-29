# td_mgr.py
import ray
import threading
import torch
import time
from torch import Tensor
from typing import List, Dict, Optional
from dataclasses import dataclass, field

from mindspeed_rl.trainer.utils.td_client import DEFAULT_TOPIC
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.utils.metrics import Metric
from mindspeed_rl.trainer.utils.td_data import TensorDockShard
from mindspeed_rl.trainer.utils.td_utils import get_seqlen_balanced_partitions


@dataclass()
class TopicMeta:
    #TODO 目前是prompts作为分配到每个TD_DATA的最小粒度，后面可能要sample

    prompts_num: int
    n_samples_per_prompt: int
    nums_td_data: int
    metrics: Metric
    experience_columns: List[str]
    experience_consumers: List[str]

    max_len: int = field(init=False)
    prompts_per_shard: int = field(init=False)
    prompts_per_shard_last: int = field(init=False)
    per_shard_max_len_list: List[int] = field(init=False)
    shard_sample_offsets: List[int] = field(init=False)

    experience_data_status: Dict[str, Tensor] = field(init=False)
    experience_consumer_status: Dict[str, Tensor] = field(init=False)
    consumer_sampling_lock: Dict[str, threading.Lock] = field(init=False)
    reward_tag_mask: Tensor = field(init=False)

    def __post_init__(self):
        self.max_len = self.prompts_num * self.n_samples_per_prompt
        if self.nums_td_data <= 0:
            raise ValueError("nums_td_data must be > 0")
        base = self.prompts_num // self.nums_td_data
        extra = self.prompts_num % self.nums_td_data
        self.prompts_per_shard = base
        self.prompts_per_shard_last = base + extra
        self.seq_len_list = []

        self.per_shard_max_len_list = [
            (base * self.n_samples_per_prompt) if i < self.nums_td_data - 1
            else (self.prompts_per_shard_last * self.n_samples_per_prompt)
            for i in range(self.nums_td_data)
        ]

        self.timeout = 5.0
        self.shard_sample_offsets = []
        running = 0
        for i in range(self.nums_td_data):
            self.shard_sample_offsets.append(running)
            running += self.per_shard_max_len_list[i]

        self.experience_data_status = {
            col: torch.zeros(self.max_len, dtype=torch.int32) for col in self.experience_columns
        }
        self.consumer_columns = {}
        self.prefetch_request_index_lock = threading.Lock()
        self.cur_index = 0
        self.consumer_columns = {}

        self.experience_consumer_status = {
            cons: torch.zeros(self.max_len, dtype=torch.int32) for cons in self.experience_consumers
        }
        self.consumer_sampling_lock = {
            key: threading.Lock() for key in self.experience_consumers
        }
        self.reward_tag_mask = torch.zeros(self.max_len, dtype=torch.int32)

@ray.remote(max_concurrency=100, num_cpus=10, name="TensorDockManager")
class TensorDockManager:
    def __init__(self, nums_td_data: int = 1, base_port: Optional[int] = None) -> None:
        """
        Manager initialization.
        - nums_td_data: Number of TD_DATA shards to create.
        - base_port: Starting port number for TD_DATA servers. If None, shards bind to a random available port.
        """
        self.logger = Loggers(self.__class__.__name__).get_logger()
        self.nums_td_data = nums_td_data
        # if(self.nums_td_data>8):
        #     raise ValueError("Not support TD_DATA nums larger than 8.")

        self.topics: Dict[str, TopicMeta] = {}

        self.data_actors = []        # Ray actor handles for TD_DATA shards
        self.data_endpoints = []     # ZMQ endpoints (addresses) for each shard

        self.check_event = threading.Event()  # 用于通知检查结果
        self.check_result = None  # 用于存储检查结果
        self.running = True  # 控制后台检查线程的运行状

        self.batch_seqlen_balance_mapper = {
            "ref_log_prob": ["prompt_length", "response_length"],
            "actor_log_prob": ["prompt_length", "response_length"],
            "reward_scores": ["prompt_length", "response_length"],
            "actor_train": ["prompt_length", "response_length"]
        }

        #TODO: 以下是检测所有Ray结点，并依此尽量分散放置TD_DATA来避免TD_DATA都在同一个物理节点上，该方案并不优雅
        all_nodes = [node for node in ray.nodes() if node["Alive"]]
        target_node_ips = [
            node["NodeManagerAddress"]
            for node in all_nodes
            if node["Resources"].get("CPU", 0) >= 1
        ]
        if not target_node_ips:
            raise RuntimeError("No available Ray nodes with CPU resources.")
         
        for i in range(nums_td_data):
            
            port = None if base_port is None else base_port + i
            
            # Round-robin allocate TD_DATA
            node_ip = target_node_ips[i % len(target_node_ips)]  
            data_actor = TensorDockShard.options(
                resources={f"node:{node_ip}": 0.01},
                name=f"TensorDockShard_{i}"
            ).remote(
                i,
                port,
            )
            self.data_actors.append(data_actor)

        # Fetch endpoints concurrently to avoid serial waits.
        endpoint_refs = [a.get_endpoint.remote() for a in self.data_actors]
        self.data_endpoints = ray.get(endpoint_refs)

        self.logger.info(f"TD_MGR: Initialized {nums_td_data} data shards with endpoints: {self.data_endpoints}")

        # Timing accumulators (seconds) stored in a single dict (name -> seconds).
        # Custom items can be added at runtime. Values use 6-decimal precision.
        self._timing_lock = threading.Lock()
        self._timings: Dict[str, float] = {
            "put": 0.0,
            "get": 0.0,
            "put_prompt": 0.0,
            "dispatch": 0.0,
        }

    def register_consumer_columns_mapping(self, columns_dict: Dict[str, List[str]], topic) -> List[str]:
        current_columns = self.topics[topic].consumer_columns
        overridden_keys = [key for key in columns_dict if key in current_columns]
        current_columns.update(columns_dict)
        return overridden_keys

    def get_columns(self,topic,consumer) -> List[str]:
        return self.topics[topic].consumer_columns[consumer]

    def prefetch_request_index(self, experience_num,topic=DEFAULT_TOPIC):
        """

        Args:
            experience_num: experience sample nums.

        Returns: request index list.

        """
        if self.topics[topic].cur_index >= self.topics[topic].max_len:
            return None
        with self.topics[topic].prefetch_request_index_lock:
            request_index = list(range(self.topics[topic].cur_index, min(self.topics[topic].cur_index + experience_num, self.topics[topic].max_len)))
            self.topics[topic].cur_index += experience_num
        return request_index

    def register_consumer_columns_mapping(self, columns_dict: Dict[str, List[str]], topic) -> List[str]:
        current_columns = self.topics[topic].consumer_columns
        overridden_keys = [key for key in columns_dict if key in current_columns]
        current_columns.update(columns_dict)
        return overridden_keys

    def get_columns(self,topic,consumer) -> List[str]:
        return self.topics[topic].consumer_columns[consumer]

    def set_seq_len_list(self, topic, index, prompt_lengths, response_lengths):

        # 假设 seq_len_list 还不存在，初始化它
        if not hasattr(self, 'seq_len_list'):
            max_len = self.topics[topic].max_len
            self.topics[topic].seq_len_list = [0] * max_len  # 初始化为 0

        # 更新 seq_len_list
        for i, idx in enumerate(index):
            if idx <self.topics[topic].max_len:
                self.topics[topic].seq_len_list[idx] = prompt_lengths[i] + response_lengths[i]
        
    def add_topic(
        self,
        topic: str,
        prompts_num: int,
        n_samples_per_prompt: int,
        experience_columns: List[str],
        experience_consumers: List[str],
        timeout = 5.0,
        metrics=None,
    ) -> None:
        """
        Register a topic and create storage tables on all shards.
        - Pure schema setup; no data is inserted here.
        - Will raise if the topic already exists.
        """
        #TODO:不同topic有不同的nums_td_data
        if topic in self.topics:
            raise ValueError(f"Topic '{topic}' already exists")
        meta = TopicMeta(
            prompts_num=prompts_num,
            n_samples_per_prompt=n_samples_per_prompt,
            nums_td_data=self.nums_td_data,
            metrics=metrics,
            experience_columns=experience_columns,
            experience_consumers=experience_consumers,
        )
        self.topics[topic] = meta
        for i, actor in enumerate(self.data_actors):
            per_shard_max_len_i = meta.per_shard_max_len_list[i]
            global_offset = meta.shard_sample_offsets[i]
            ray.get(actor.add_experience_table.remote(
                topic=topic,
                max_len=per_shard_max_len_i,
                global_offset=global_offset,
                experience_columns=meta.experience_columns,
            ))
        #self.logger.info(
        #    f"TD_MGR: Added topic '{topic}' across {self.nums_td_data} shards "
        #    f"(per_shard_max_len={per_shard_max_len})"
        #)

    def delete_topic(self, topic: str) -> None:
        """
        Delete the specified topic by removing its tables from all shards and clearing metadata.
        """
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        # Remove tables from each data shard
        for actor in self.data_actors:
            ray.get(actor.remove_experience_table.remote(topic))
        # Remove metadata
        del self.topics[topic]
        #self.logger.info(f"TD_MGR: Deleted topic '{topic}'")

    def clear_topic(self, topic: str):
        """
        Clear ONLY the specified topic across all shards and reset its status tracking.
        """
        # Instruct all TD_DATA shards to clear this topic
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        for actor in self.data_actors:
            ray.get(actor.clear_experience_table.remote(topic))
        # Reset per-topic statuses
        meta = self.topics[topic]
        meta.experience_data_status = {
            col: torch.zeros(meta.max_len, dtype=torch.int32) for col in meta.experience_columns
        }
        meta.experience_consumer_status = {
            cons: torch.zeros(meta.max_len, dtype=torch.int32) for cons in meta.experience_consumers
        }
        # Reset reward tag mask.
        meta.reward_tag_mask = torch.zeros(meta.max_len, dtype=torch.int32)

        if meta.metrics is not None:
            meta.metrics.reset()
        #self.logger.info(f"TD_MGR: Topic '{topic}' has been cleared.")

    def resize_topic(self, topic: str, prompts_num: int, n_samples_per_prompt: int) -> None:
        """
        Resize the specified topic by deleting it and creating a new one with updated sizes.
        Other parameters (columns, consumers, metrics) are preserved.
        """
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        # Preserve existing parameters
        old_meta = self.topics[topic]
        experience_columns = old_meta.experience_columns
        experience_consumers = old_meta.experience_consumers
        metrics = old_meta.metrics
        # Delete existing topic
        self.delete_topic(topic)
        # Add new topic with updated sizes
        self.add_topic(topic, prompts_num, n_samples_per_prompt,
                       experience_columns, experience_consumers, metrics)
        #self.logger.info(
        #    f"TD_MGR: Resized topic '{topic}' to prompts_num={prompts_num}, "
        #    f"n_samples_per_prompt={n_samples_per_prompt}"
        #)

    def get_shard_for_indexes(
        self,
        topic: str,
        indexes: List[int]
    ) -> Dict[str, List[int]]:
        """
        Determine which TD_DATA shard(s) should handle the given global indexes
        for a put_experience operation, and group indexes by shard endpoint.
        """
        if not indexes:
            raise ValueError("No indexes provided for get_shard_for_indexes.")

        # Validate topic and global range (per-topic)
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        meta = self.topics[topic]
        if min(indexes) < 0 or max(indexes) >= meta.max_len:
            raise ValueError(f"Indexes out of global range [0, {meta.max_len}).")

        # Prepare mapping from endpoint -> list of indexes
        endpoint_map: Dict[str, List[int]] = {ep: [] for ep in self.data_endpoints}

        # Group each index by its shard
        for idx in indexes:
            shard_id = self._find_shard_id(meta, idx)
            if shard_id is None:
                raise ValueError(f"Index {idx} does not belong to any shard.")
            endpoint_map[self.data_endpoints[shard_id]].append(idx)

        # Remove shards with no assigned indexes
        return {ep: idxs for ep, idxs in endpoint_map.items() if idxs}

    def allocate_shard_for_indexes(self, consumer, indexes: List[int],topic=DEFAULT_TOPIC) -> Dict[str, List[int]]:
        self.topics[topic].experience_consumer_status[consumer][indexes] = 1
        experience_columns = self.get_columns(topic,consumer)
        if len(indexes) == 0:
            return [[] for _ in range(len(experience_columns))]

        if max(indexes) >= self.topics[topic].max_len:
            raise ValueError(
                f"Get experience index {max(indexes)} exceeds the Transfer Dock range {self.topics[topic].max_len}."
            )

        start_time = time.time()
        ready_indexes = []
        while True:
            current_ready = []
            for idx in indexes:
                all_ready = True
                for col in experience_columns:
                    if self.topics[topic].experience_data_status[col][idx] != 1:
                        all_ready = False
                        break
                if all_ready:
                    current_ready.append(idx)

            new_ready = [idx for idx in current_ready if idx not in ready_indexes]
            if new_ready:
                ready_indexes.extend(new_ready)

            if len(ready_indexes) == len(indexes):
                break

            elapsed_time = time.time() - start_time
            if elapsed_time > self.topics[topic].timeout:
                logger.info(f"TIMEOUT: data_ready has slept {elapsed_time} seconds, some indexes may not be ready")
                break

            time.sleep(0.1)

        return self.get_shard_for_indexes(topic, ready_indexes)

    def allocate_shard_and_indexes(
        self,
        topic: str,
        consumer: str,
        experience_columns: List[str],
        experience_count: int,
        get_n_samples: bool,
        reward_tags: str = None
    ) -> Optional[Dict[str, List[int]]]:
        """
        Allocate a set of global indexes for a consumer and group them by shard endpoint.

        Steps:
        1. Validate the consumer and sampling parameters.
        2. Sample ready global indexes (either in multiples of n_samples_per_prompt or freely).
        3. Map each chosen index to its owning shard via shard_sample_offsets.
        4. Group indexes by the shard's ZMQ endpoint.
        5. Return a dict: { endpoint_str: [global_idx, ...], ... }.

        Returns:
            A dict mapping each shard endpoint to the list of global indexes
            that consumer should fetch from that shard. Returns None if no
            indexes are available.
        """
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        meta = self.topics[topic]

        # 1. Validate consumer
        if consumer not in meta.experience_consumers:
            raise ValueError(f"Consumer '{consumer}' not recognized.")

        if experience_count is None:
            raise ValueError("experience_count must be specified when indexes are not provided.")

        if get_n_samples and (experience_count % meta.n_samples_per_prompt != 0):
            raise ValueError(
                f"get_n_samples=True requires experience_count ({experience_count}) "
                f"to be divisible by n_samples_per_prompt ({meta.n_samples_per_prompt})."
            )

        # 2. Sample ready indexes
        try:
            self.logger.debug(
                f"consumer:{consumer},experience_count:{experience_count},experience_columns:{experience_columns},reward_tag:{reward_tags} ")
            if get_n_samples:
                chosen = self._sample_ready_index_n_samples(
                    consumer,
                    experience_count,
                    experience_columns,
                    reward_tags=reward_tags
                )
            else:
                chosen = self._sample_ready_index(
                    consumer,
                    experience_count,
                    experience_columns,
                    reward_tags=reward_tags
                )
        except Exception as e:
            self.logger.error(f"Error during sampling: {str(e)}", exc_info=True)
            chosen = None

        if not chosen:
            # No data available
            return None

        # 3. Group by shard
        # TODO 只适用行均分
        allocation: Dict[str, List[int]] = {ep: [] for ep in self.data_endpoints}
        for idx in chosen:
            shard_id = self._find_shard_id(meta, idx)
            if shard_id is None:
                raise RuntimeError(f"Index {idx} does not belong to any shard")
            ep = self.data_endpoints[shard_id]
            allocation[ep].append(idx)

        # 4. Prune empty entries
        return {ep: idxs for ep, idxs in allocation.items() if idxs}
    
    def _sample_ready_index(
            self,
            topic,
            consumer: str,
            experience_count: int,
            experience_columns: List[str],
            use_batch_seqlen_balance: bool = False,
            target_seq_len: int = None,
            reward_tags: str=None,
    ) -> Optional[List[int]]:
        # reward_tags is 'reward': mask is 1
        # reward_tags is 'neural_checker': mask is 2
        # TODO check data_status需要锁吗？
        meta = self.topics[topic]

        if isinstance(reward_tags, str):
            if reward_tags == 'reward':
                reward_tags = 1
            elif reward_tags == 'neural_checker':
                reward_tags = 2
            else:
                raise ValueError(f"Unknown reward_tags '{reward_tags}'")

        with meta.consumer_sampling_lock[consumer]:
            not_consumed_indexes = meta.experience_consumer_status[consumer] == 0
            data_ready_indexes = torch.all(
                torch.stack(
                    [meta.experience_data_status[single_column] == 1 for single_column in experience_columns]
                ), dim=0,
            )

            if reward_tags is not None:
                tag_mask = (meta.reward_tag_mask == reward_tags)
                data_ready_indexes &= tag_mask

            usable_indexes = (not_consumed_indexes & data_ready_indexes).nonzero(as_tuple=True)[0]

            if len(usable_indexes) < experience_count:
                if reward_tags is None:
                    return None
                else:
                    experience_count = len(usable_indexes)

            if consumer in self.batch_seqlen_balance_mapper and use_batch_seqlen_balance and len(
                    usable_indexes) % experience_count == 0:
                sampled_indexes = self.batch_seqlen_balance_sampler(
                    topic,consumer, usable_indexes, experience_count, get_n_samples=False
                )
                if not sampled_indexes:
                    return None
            else:
                sampled_indexes = self.batch_balencing_sampler(
                    topic,experience_columns, usable_indexes, experience_count, target_seq_len
                )

            # if experience_count > 0:
            #     sampled_indexes = self.random_sampler(
            #         usable_indexes, experience_count
            #     )
            #     meta.experience_consumer_status[consumer][sampled_indexes] = 1
            # else:
            #     sampled_indexes = None

        return sampled_indexes
    
    def _sample_ready_index_n_samples(
            self,
            topic,
            consumer: str,
            experience_count: int,
            experience_columns: List[str],
            target_seq_len: int = None,
            use_batch_seqlen_balance: bool = False,
            reward_tags: str=None,
    ) -> Optional[List[int]]:
        # reward_tags is 'reward': mask is 1
        # reward_tags is 'neural_checker': mask is 2
        meta = self.topics[topic]
        if isinstance(reward_tags, str):
            if reward_tags == 'reward':
                reward_tags = 1
            elif reward_tags == 'neural_checker':
                reward_tags = 2
            else:
                raise ValueError(f"Unknown reward_tags '{reward_tags}'")

        experience_count_n_samples = experience_count // meta.n_samples_per_prompt
        with meta.consumer_sampling_lock[consumer]:
            experience_consumer_status_n_samples = (
                1 - torch.all(
                    torch.reshape(
                        meta.experience_consumer_status[consumer],
                        (meta.prompts_num, meta.n_samples_per_prompt)
                    ) == 0,
                    dim=1
                ).int()
            )
            not_consumed_indexes = experience_consumer_status_n_samples == 0

            experience_data_status_n_samples = {}
            for key, value in meta.experience_data_status.items():
                experience_data_status_n_samples[key] = torch.all(
                    torch.reshape(value, (meta.prompts_num, meta.n_samples_per_prompt)) == 1,
                    dim=1
                ).int()
            data_ready_indexes = torch.all(
                torch.stack([experience_data_status_n_samples[col] == 1 for col in experience_columns]),
                dim=0
            )
    
                
            if reward_tags is not None:
                mask_mat = meta.reward_tag_mask.reshape(meta.prompts_num, meta.n_samples_per_prompt)
                prompt_tags = mask_mat[:, 0]
                data_ready_indexes &= (prompt_tags == reward_tags)
 
            usable_indexes = (not_consumed_indexes & data_ready_indexes).nonzero(as_tuple=True)[0]
            if len(usable_indexes) < experience_count_n_samples:
                if reward_tags is None:
                    return None
                else:
                    ####### important notice, if we have reward models and reward tags, for each tag, the sample number is smaller than experience_count ######
                    experience_count_n_samples = len(usable_indexes)

            # if experience_count_n_samples > 0:
            #     sampled_indexes_n_sample = self.random_sampler(
            #         usable_indexes,
            #         experience_count_n_samples,
            #     )
            # else:
            #     sampled_indexes_n_sample = []

            if consumer in self.batch_seqlen_balance_mapper and use_batch_seqlen_balance and len(
                    usable_indexes) % experience_count_n_samples == 0:
                sampled_indexes_n_sample = self.batch_seqlen_balance_sampler(
                    consumer, usable_indexes, experience_count_n_samples, get_n_samples=True
                )
                if not sampled_indexes_n_sample:
                    return None
            else:
                sampled_indexes_n_sample = self.batch_balencing_sampler(
                    experience_columns,
                    usable_indexes,
                    experience_count_n_samples,
                    target_seq_len,
                )

            sampled_indexes = []
            for n_sample_index in sampled_indexes_n_sample:
                index_list = []
                for index in range(
                        n_sample_index * meta.n_samples_per_prompt,
                        (n_sample_index + 1) * meta.n_samples_per_prompt
                ):
                    index_list.append(index)

                sampled_indexes += index_list
            
            if not sampled_indexes:
                return None
            meta.experience_consumer_status[consumer][sampled_indexes] = 1
            
        return sampled_indexes

    def random_sampler(self, usable_indexes, experience_count):
        weights = torch.ones(len(usable_indexes))
        sampled_indexes_idx = torch.multinomial(weights, experience_count, replacement=False).tolist()
        sampled_indexes = [int(usable_indexes[i]) for i in sampled_indexes_idx]

        return sampled_indexes

    def batch_seqlen_balance_sampler(
            self, topic,consumer, usable_indexes, experience_count, get_n_samples=False
    ):
        if len(usable_indexes) == experience_count:
            sampled_indexes = [int(usable_indexes[i]) for i in range(experience_count)]
            return sampled_indexes

        if get_n_samples:
            seq_len_list = [
                sum([
                    self.topics[topic].seq_len_list[idx * self.topics[topic].n_samples_per_prompt + addition]
                    for addition in range(self.topics[topic].n_samples_per_prompt)
                ])
                for idx in usable_indexes
            ]
        else:
            seq_len_list = [
                self.topics[topic].seq_len_list[idx]
                for idx in usable_indexes
            ]

        self.seq_len_dict = {idx: length for idx, length in zip(usable_indexes, seq_len_list)}

        k_partitions = len(seq_len_list) // experience_count
        sampled_indexes_idx =  get_seqlen_balanced_partitions(seq_len_list, k_partitions, equal_size=True)
        if len(sampled_indexes_idx) > 0:
            sampled_indexes = [int(usable_indexes[i]) for i in sampled_indexes_idx[0]]
        else:
            sampled_indexes = None
        return sampled_indexes

    def batch_balencing_sampler(
        self,topic, experience_columns, usable_indexes, experience_count, target_seq_len=None
    ):
        if target_seq_len is None:
            weights = torch.ones(len(usable_indexes))
        else:
            seq_len = torch.tensor(
                [
                    sum([self.topics[topic].seq_len_list[key][idx] for key in experience_columns])
                    for idx in usable_indexes
                ]
            )
            weights = torch.sigmoid(1 / (torch.abs(seq_len - target_seq_len) + 0.001), dim=0)

        sampled_indexes_idx = torch.multinomial(weights, experience_count, replacement=False).tolist()
        sampled_indexes = [int(usable_indexes[i]) for i in sampled_indexes_idx]

        return sampled_indexes





    def all_consumed(self, topic: str, consumer: str) -> bool:
        """
        Check if the given consumer has consumed all data in the Transfer Dock.
        Returns True if all indices have been consumed by this consumer.
        """
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        meta = self.topics[topic]
        if consumer not in meta.experience_consumers:
            raise ValueError(f"Consumer '{consumer}' not recognized.")
        # Sum of consumer status for all indices equals total length indicates all consumed
        return int(meta.experience_consumer_status[consumer].sum().item()) == meta.max_len

    def start_background_check(self, topic: str, column: str, timeout: Optional[float]):
        """
        启动一个后台线程，定期检查 all_updated 条件。
        """

        def check_loop():
            start_time = time.time()
            while self.running:
                if timeout is not None and (time.time() - start_time) > timeout:
                    self.check_result = False
                    self.check_event.set()
                    return

                # 检查条件
                if self.all_updated_check(topic, column):
                    self.check_result = True
                    self.check_event.set()
                    return

                # 短暂停顿，避免高 CPU 使用
                time.sleep(0.1)

        check_thread = threading.Thread(target=check_loop)
        check_thread.start()

    def all_updated_check(self, topic: str, column: str) -> bool:
        """
        检查 all_updated 条件（独立的方法，便于测试和复用）。
        """
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        meta = self.topics[topic]
        if column not in meta.experience_columns:
            raise ValueError(f"Column '{column}' not recognized.")
        return int(meta.experience_data_status[column].sum().item()) == meta.max_len

    def all_updated_blocked(self, topic: str, column: str, timeout: Optional[float] = None) -> bool:
        """
        Check if all data in the specified column has been updated (filled).
        This method blocks until the condition is met or the timeout is reached.

        Args:
            topic (str): The topic to check.
            column (str): The column to check.
            timeout (float, optional): Maximum time to wait in seconds.
                                      If None, wait indefinitely. Default: None.

        Returns:
            bool: True if all entries in the column are updated before timeout.
                  False if timeout is reached before condition is met.

        Raises:
            ValueError: If topic or column is invalid.
        """
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        meta = self.topics[topic]
        if column not in meta.experience_columns:
            raise ValueError(f"Column '{column}' not recognized.")

        # 清除之前的检查结果
        self.check_event.clear()
        self.check_result = None

        # 启动后台检查线程
        self.start_background_check(topic, column, timeout)

        try:
            # 阻塞等待检查结果
            self.check_event.wait(timeout=timeout)
            return self.check_result if self.check_result is not None else False
        except KeyboardInterrupt:
            # 处理用户中断
            self.running = False
            return False
        finally:
            # 确保后台线程停止
            self.running = False

    # def stop_background_check(self):
    #     """
    #     停止后台检查线程。
    #     """
    #     self.running = False
    #     self.check_event.set()  # 唤醒可能阻塞的线程

    def all_updated(self, topic: str, column: str) -> bool:
        """
        Check if all data in the specified column has been updated (filled).
        Returns True if all entries in that column are marked as updated.
        """
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        meta = self.topics[topic]
        if column not in meta.experience_columns:
            raise ValueError(f"Column '{column}' not recognized.")
        return int(meta.experience_data_status[column].sum().item()) == meta.max_len

    def reset_all(self):
        """
        Fully reset to post-__init__ state:
        - Instruct all shards to drop ALL topic tables.
        - Remove ALL topics metadata.
        - Reset timings to initial values.
        """
        # Drop all per-topic tables in every shard (after this, shards have no topics).
        for actor in self.data_actors:
            ray.get(actor.reset_all.remote())
        # Remove manager-side topics and associated runtime state.
        self.topics = {}
        # Reset timings to the same initial keys/values as in __init__.
        with self._timing_lock:
            self._timings = {
                "put": 0.0,
                "get": 0.0,
                "put_prompt": 0.0,
                "dispatch": 0.0,
            }
        self.logger.info("TD_MGR: Fully reset to post-__init__ state (no topics present).")

    def shutdown(self):
        """
        Terminate all TD_DATA actors (optional cleanup).
        """
        for actor in self.data_actors:
            ray.kill(actor)
        self.data_actors = []
        self.data_endpoints = []
        self.logger.info("TD_MGR: All data shards have been shut down.")
    
    def get_shard_sample_counts(self, topic: str) -> List[int]:
        """Return the number of samples assigned to each shard for a topic."""
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        meta = self.topics[topic]
        return list(meta.per_shard_max_len_list)

    def get_all_endpoints(self) -> List[str]:
        """Return the list of all TD_DATA endpoints (for broadcasting or debugging)."""
        return self.data_endpoints

    def get_n_samples_per_prompt(self, topic: str) -> int:
        """Return _n_samples_per_prompt for the given topic."""
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        return self.topics[topic].n_samples_per_prompt
    
    def update_data_status(self, topic: str, indexes: List[int], columns: List[str]) -> None:
        """
        Update the data readiness status for given columns at specified indexes.
        This should be called by TD_DATA shards after they finish storing new data.
        """
        #TODO check 线程安全性
        #TODO check 是否要同步去做
        if not indexes or not columns:
            return
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        meta = self.topics[topic]
        # Mark each specified column as updated (1) at those index positions
        for col in columns:
            if col in meta.experience_data_status:
                # Set status to 1 for all given indexes in this column
                meta.experience_data_status[col][indexes] = 1  # advanced indexing on torch tensor
        # Note: We do not alter consumer statuses here. Consumers will be marked upon get_experience.
        
    def set_reward_tag_mask(self, topic: str, prompt_reward_tags: Tensor) -> None:
        """
        Obtain the list of reward tags corresponding to each prompt and expand (replicate) it for each sample.
        """
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        meta = self.topics[topic]
        tag_tensor = torch.tensor(prompt_reward_tags, dtype=torch.int32)
        if tag_tensor.numel() != meta.prompts_num:
            raise ValueError("Length of prompt_reward_tags must equal prompts_num")
        meta.reward_tag_mask = tag_tensor.repeat_interleave(meta.n_samples_per_prompt,dim=0) 
    
    def get_metrics(self, topic: str):
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        return self.topics[topic].metrics

    def update_metrics(self, topic: str, key="", value=None, cumulate=False):
        if topic not in self.topics:
            raise ValueError(f"Unknown topic '{topic}'")
        metrics = self.topics[topic].metrics
        if metrics is None:
            return
        metrics.update(key, value, cumulate=cumulate)

    def init_ready(self):
        return True
    
    def create_timing_item(self, name: str) -> None:
        """
        Create (or ensure) a custom timing item initialized to 0.0 seconds.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("Timing item name must be a non-empty string")
        with self._timing_lock:
            if name in self._timings:
                raise ValueError(f"Timing item '{name}' already exists")
            self._timings[name] = 0.0
    
    def accumulate_timing(self, name: str, seconds: float) -> None:
        """
        Add elapsed time (in seconds) to a timing item.
        Value should come from time.perf_counter() deltas. Stored with 6-decimal precision.
        """
        val = round(float(seconds), 6)
        with self._timing_lock:
            cur = self._timings.get(name, 0.0)
            self._timings[name] = round(cur + val, 6)

    def get_timing(self, name: str) -> float:
        """
        Get accumulated time in seconds (6-decimal precision) for the given name.
        """
        with self._timing_lock:
            if name in self._timings:
                return round(self._timings[name], 6)
        raise ValueError(f"Unknown timing name '{name}'")
    
    def get_timings(self) -> Dict[str, float]:
        """
        Return a dict of all accumulated timings (seconds, 6-decimal precision),
        including built-ins and any custom items.
        """
        with self._timing_lock:
            return {k: round(v, 6) for k, v in self._timings.items()}
        
    def reset_timings(self) -> None:
        """
        Reset all accumulated timings to zero.
        """
        with self._timing_lock:
            self._timings = {k: 0.0 for k in self._timings.keys()}

    def _find_shard_id(self, meta: TopicMeta, global_index: int) -> Optional[int]:
        if global_index < 0 or global_index >= meta.max_len:
            return None
        for i in range(self.nums_td_data):
            lo = meta.shard_sample_offsets[i]
            hi = lo + meta.per_shard_max_len_list[i]
            if lo <= global_index < hi:
                return i
        return None

    def get_max_len(self, topic: str) -> int:
        meta = self.topics[topic]
        return meta.max_len
