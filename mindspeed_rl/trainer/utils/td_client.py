# td_client.py
import copy
import logging
import zmq
import pickle
import ray
import time
import threading
from typing import Dict, List, Union, Optional, Tuple

from mindspeed_rl.utils.pad_process import padding_dict_to_tensor_dict
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.nn import functional as F
from common.logging import ManageLogger

from trainer.rlxf.utils.metrics import Metric
from trainer.rlxf.utils.td_utils import deserialize_tensor_lists, pad_data_dict, trans_data_dict_to_experience, unpad_data_dict, serialize_tensor_lists, get_no_pad_length



DEFAULT_TOPIC = "Trainer"

class TensorDockClient:
    def __init__(self, manager_handle):
        """
        Initialize the client interface.
        - manager_handle: A Ray actor handle for TD_MGR.
        """
        self.manager = manager_handle
        # Each client will have its own ZMQ context and can reuse sockets.
        self.zmq_context = zmq.Context.instance()
        self.sockets: Dict[str, zmq.Socket] = {}  # cache Dealer sockets per endpoint
        # Per-thread storage for ZMQ sockets to ensure thread-safety.
        # ZeroMQ sockets are not thread-safe; each thread must use its own sockets.
        self._local = threading.local()
        self.logger = ManageLogger(self.__class__.__name__).get_logger()

    def _get_socket(self, endpoint: str) -> zmq.Socket:
        """Get or create a Dealer socket connected to the given endpoint."""
        # Use thread-local sockets because ZeroMQ sockets are not thread-safe.
        if not hasattr(self._local, "sockets"):
            self._local.sockets = {}
        tl_sockets: Dict[str, zmq.Socket] = self._local.sockets
        if endpoint in tl_sockets:
            return tl_sockets[endpoint]
        sock = self.zmq_context.socket(zmq.DEALER)
        sock.connect(endpoint)
        tl_sockets[endpoint] = sock
        return sock

    def add_topic(
        self,
        prompts_num: int,
        n_samples_per_prompt: int,
        experience_columns: List[str],
        experience_consumers: List[str],
        metrics: Metric,
        topic: str = DEFAULT_TOPIC,
    ) -> None:
        """
        Register a topic on the manager and provision per-shard storage.
        - Pure schema setup; no data is inserted here.
        - Raises if the topic already exists.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        if not topic:
            raise ValueError("Topic must be non-empty")
        ray.get(self.manager.add_topic.remote(
            topic, prompts_num, n_samples_per_prompt, experience_columns, experience_consumers, metrics
        ))
        self.logger.info(
            f"TD_Client: Created topic '{topic}' with prompts_num={prompts_num}, "
            f"n_samples_per_prompt={n_samples_per_prompt}, "
            f"experience_columns={experience_columns}, "
            f"experience_consumers={experience_consumers}"
        )
    def delete_topic(self, topic: str = DEFAULT_TOPIC) -> None:
        """
        Delete the specified topic, including tables on the manager and all shards.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        ray.get(self.manager.delete_topic.remote(topic))
        self.logger.info(f"TD_Client: Deleted topic '{topic}'")

    def clear_topic(self, topic: str = DEFAULT_TOPIC):
        """Clear data the specified topic across all shards, and reset its manager-side states."""
        if topic is None:
            topic = DEFAULT_TOPIC
        ray.get(self.manager.clear_topic.remote(topic))
        self.logger.info(f"TD_Client: Cleared data for topic '{topic}'.")

    def clear_and_resize_topic(self, prompts_num: int, n_samples_per_prompt: int, topic: str = DEFAULT_TOPIC) -> None:
        """
        Clear and resize the specified topic. Other parameters (column names, consumers, metrics) are preserved.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        ray.get(self.manager.resize_topic.remote(
            topic, prompts_num, n_samples_per_prompt
        ))
        self.logger.info(
            f"TD_Client: Resized topic '{topic}' to prompts_num={prompts_num}, "
            f"n_samples_per_prompt={n_samples_per_prompt}"
        )

    def put_prompts_experience( 
        self,
        batch: Dict[str, Union[Tensor, List[Tensor]]],
        dataset_additional_keys: List[str] = None,
        topic: str = DEFAULT_TOPIC,
        indexes=None,
        add_another_batch=False,
        ):
        """
        Put data into specified columns and rows, then pad to TensorDict.

        Args:
            topic: Name of the topic to which this data belongs.
            batch: A dict of **unpadded** sequences, must include 'prompts'.
            dataset_additional_keys: Other column names excepts 'prompts' and 'prompts_length' to store in td.
            pad_id: Deprecated here (input is unpadded), kept for backward-compat.
            indexes: Batch datas indexes.


        1. Compute true lengths of each unpadded prompt.
        2. Build a return data_dict (replicated by n_samples_per_prompt) and pad to TensorDict.
        3. Build a distribution data_dict (NOT replicated) for shard-slicing to keep old behavior.
        4. Convert the distribution data_dict to experience entries.
        5. Fetch shard endpoints and counts, then split the experience list into slices per shard.
        6. Send each shard its corresponding slice over ZMQ using PUT_PROMPT messages (if distribute=True).
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        start_time = time.perf_counter()

        n_samples_per_prompt = ray.get(self.manager.get_n_samples_per_prompt.remote(topic))

        # 1) Compute prompt lengths from unpadded inputs
        prompts_data = batch["prompts"]
        # lengths per original prompt (unreplicated)
        _orig_prompt_lengths = [torch.tensor([len(p)]) for p in prompts_data]
        # replicated lengths for return TensorDict
        prompt_length = [l for l in _orig_prompt_lengths for _ in range(n_samples_per_prompt)]


        # 2) Replicate prompts according to n_samples_per_prompt
        prompts = []
        for prompt in prompts_data:
            for _ in range(n_samples_per_prompt):
                prompts.append(copy.deepcopy(prompt))

        # 3) Replicate additional keys if present
        add_vals = {}
        if dataset_additional_keys:
            for add_key in dataset_additional_keys:
                if add_key in batch:
                    vals = []
                    for v in batch[add_key]:
                        for _ in range(n_samples_per_prompt):
                            vals.append(v)
                    add_vals[add_key] = vals

        # 4) Build data_dict -> pad to TensorDict
        data_dict = {"prompt_length": prompt_length, "prompts": prompts, **add_vals}
        return_dict = padding_dict_to_tensor_dict(data_dict)

        # 5) Index handling aligned with original behavior
        prompt_nums = len(prompt_length)
        if add_another_batch:
            # shift indexes to append right after current tensor length
            indexes = [prompt_nums + i for i in range(prompt_nums)]
        elif indexes is None:
            indexes = [i for i in range(prompt_nums)]

        dist_dict: Dict[str, List[Tensor]] = {
            "prompts": list(prompts_data),
            "prompt_length": _orig_prompt_lengths,
        }

        if dataset_additional_keys:
            for key in dataset_additional_keys:
                if key in batch:
                    dist_dict[key] = list(batch[key])

        experience_columns, experience = trans_data_dict_to_experience(dist_dict)

        # 6. Partition experience entries and send to shards
        endpoints = ray.get(self.manager.get_all_endpoints.remote())
        # n_samples_per_prompt already resolved above
        sample_counts = ray.get(self.manager.get_shard_sample_counts.remote(topic))
        prompt_counts = [cnt // n_samples_per_prompt for cnt in sample_counts]

        start = 0
        for i, count in enumerate(prompt_counts):
            if count <= 0:
                continue
            end = start + count
            sub_experience = [
                col_vals[start:end]
                for col_vals in experience
            ]
            start = end

            sock = self._get_socket(endpoints[i])

            sub_experience_bytes = serialize_tensor_lists(sub_experience)
            payload = {
                "topic": topic,
                "experience_columns": experience_columns,
                "experience_bytes": sub_experience_bytes,
                "n_samples_per_prompt": n_samples_per_prompt,
            }

            tosend = pickle.dumps(payload)
            sock.send_multipart([b"PUT_PROMPT", tosend])

            reply = sock.recv_multipart()
            if reply and reply[0] == b"ACK":
                self.logger.debug(f"TD_Client: Prompt data for shard {i} sent to {endpoints[i]}")
            else:
                err = reply[0].decode() if reply else "No reply"
                raise RuntimeError(f"Failed to put prompts to shard {i}: {err}")
            self.logger.debug(f"TD_Client: Shard {i} ACK received from {endpoints[i]}")

        end_time = time.perf_counter()
        elapsed = end_time - start_time
        # print(f"[TDP] put_prompts finished, time taken: {elapsed:.3f} seconds")
        ray.get(self.manager.accumulate_timing.remote("put_prompt", float(elapsed)))
        return return_dict, indexes

    def set_reward_tag_mask(self, reward_tags: Tensor, topic: str = DEFAULT_TOPIC) -> None:
        """
        Set the reward tag mask on the manager for the given topic.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        # Separate API to decouple reward_tags from put_padded_prompts_experience.
        ray.get(self.manager.set_reward_tag_mask.remote(topic, reward_tags))

    def register_consumer_columns_mapping(self, columns_dict:Dict[str, List[str]], topic=DEFAULT_TOPIC)-> None:
        ray.get(self.manager.register_consumer_columns_mapping.remote(columns_dict,topic))


    def put_experience(
        self,
        data_dict: Dict[str, Union[Tensor, List[Tensor]]],
        indexes: List[int],
        unpad_pairs: List[Tuple[str, str, str]] = None,
        topic: str = DEFAULT_TOPIC,
    ) -> None:
        """
        Store experience data (e.g., model outputs, rewards) in TD.

        Args:
            data_dict: Mapping from column names to either:
                - a padded Tensor of shape (batch_size, ...), or
                - a List of Tensors for each example.
            indexes: Global indexes for each example, [0, prompt_num*n_samples_per_prompt).
            unpad_pairs: List of (field_name, length_field_name, pad_side) tuples for unpadding.
            **field_name** and **length_field_name** are the column names in `data_dict`
            that hold the padded tensor and its true (unpadded) length, respectively.
            **pad_side** is "left_pad" or "right_pad".
        """
        start_time = time.perf_counter()
        # TODO 检查存入数据是否在cpu上
        if topic is None:
            topic = DEFAULT_TOPIC
        if not indexes:
            raise ValueError("No indexes provided for put_experience")
        ############### Debug print #####################
       ###################################################
        # 1. Unpad if pairs are provided
        if unpad_pairs:
            data_dict = unpad_data_dict(data_dict, unpad_pairs=unpad_pairs)

        # 2. Transform into column names and per-example tensors
        columns, experience_list = trans_data_dict_to_experience(data_dict)

        # 3. Determine TD_DATA shard(s) and group indexes
        targets: Dict[str, List[int]] = ray.get(
            self.manager.get_shard_for_indexes.remote(topic, indexes)
        )

        # 4. Send each shard its subset
        #    Build a position map for slicing experience_list
        pos_map = {idx: pos for pos, idx in enumerate(indexes)}
        for endpoint, idx_subset in targets.items():
            sock = self._get_socket(endpoint)

            # slice the per-column lists for this shard's indexes
            sub_experience = [
                [col_vals[pos_map[i]] for i in idx_subset]
                for col_vals in experience_list
            ]

            # pre-serialize tensors to bytes to avoid pickle's high overhead on raw tensors
            sub_experience_bytes=serialize_tensor_lists(sub_experience)

            payload = {
                "topic": topic,
                "experience_columns": columns,
                "experience_bytes": sub_experience_bytes,
                "indexes": idx_subset,
            }
            pickled_payload = pickle.dumps(payload)

            sock.send_multipart([b"PUT", pickled_payload])
            reply = sock.recv_multipart()
            if not (reply and reply[0] == b"ACK"):
                err = reply[0].decode() if reply else "No reply"
                raise RuntimeError(f"Failed to put experience to shard {endpoint}: {err}")
            # self.logger.info(f"TD_Client: put_experience succeeded for indexes {idx_subset} to endpoint {endpoint}")
            # end_time = time.perf_counter()
            # elapsed = end_time - start_time
            # print(
            #     f"[TDP] put_experience finished, {endpoint}, time: {elapsed:.3f}s, "
            #     f"Cols: {list(data_dict.keys())}, "
            # )
        total_elapsed = time.perf_counter() - start_time
        ray.get(self.manager.accumulate_timing.remote("put", float(total_elapsed)))

    def get_experience(
        self,
        consumer: str,
        experience_columns: List[str],
        experience_count: int,
        indexes: List[int] = None,
        get_n_samples: bool = True,
        reward_tags: str = None,
        do_pad: bool = False,
        pad_id: Union[int, float] = 0,
        multiple: int = 1,
        special_pad: Dict[str, int] = None,
        topic: str = DEFAULT_TOPIC,
    ) -> Tuple[Dict[str, Union[Tensor, List[Tensor]]], List[int]]:
        """
        Retrieve experience data from the distributed Transfer Dock.

        Steps:
        1. Disallow explicit indexes (must be None for sampling).
        2. Ask the manager to allocate shard(s) and their indexes.
        3. For each shard endpoint, send a GET request over ZMQ with timeout.
        4. Collect raw lists of 1D Tensors from all shards.
        5. Optionally pad via pad_data_dict and return with global indexes.

        Returns:
            - data_batch: dict mapping column names to either
                * a padded 2D Tensor (if do_pad=True), or
                * a list of 1D Tensors (if do_pad=False)
            - returned_indexes: list of all global indexes fetched
        """
        start_time = time.perf_counter()

        if experience_columns is None:
            experience_columns = ray.get(self.manager.get_columns.remote(topic, consumer))
            if experience_columns is None:
                raise RuntimeError(f"The incoming column is empty or has not been registered.")

        if topic is None:
            topic = DEFAULT_TOPIC

        # 1. Disallow explicit indexes
        shard_map: Dict[str, List[int]] = []

        if indexes is not None:
            shard_map =  ray.get(self.manager.allocate_shard_for_indexes.remote(topic,indexes))
        else:
            # 2. Allocate shards and indexes
            shard_map = ray.get(
                self.manager.allocate_shard_and_indexes.remote(
                    topic,
                    consumer,
                    experience_columns,
                    experience_count,
                    get_n_samples,
                    reward_tags
                )
            )

        if not shard_map:
            return None, None

        # 3. Send GET to each shard and collect results with timeout
        partial_batches: Dict[str, List[Tensor]] = {col: [] for col in experience_columns}
        all_indexes: List[int] = []

        for endpoint, idxs in shard_map.items():
            sock = self._get_socket(endpoint)
            payload = {
                "topic": topic,
                "experience_columns": experience_columns,
                "indexes": idxs
            }
            sock.send_multipart([b"GET", pickle.dumps(payload)])
            reply = sock.recv_multipart()
            if not (reply and reply[0]):
                raise RuntimeError(f"No response received for GET from {endpoint}")
            if reply[0].startswith(b"ERROR:"):
                err = reply[0].decode() if reply else "No reply"
                raise RuntimeError(f"get_experience: TD_DATA shard error from {endpoint}: {err}")

            response = pickle.loads(reply[0])
            shard_experience: List[List[Tensor]] = deserialize_tensor_lists(response["experience_bytes"])
            returned = response["indexes"]

            # 4. Accumulate per-column lists and global indexes
            for col, lst in zip(experience_columns, shard_experience):
                partial_batches[col].extend(lst)
            all_indexes.extend(returned)

        # 5. Optionally pad
        data_batch: Dict[str, Union[Tensor, List[Tensor]]] = partial_batches
        if do_pad:
            pass
            # TODO unsupport now
            # should return 2D-tensors for padded data
            # data_batch = pad_data_dict(
            #    experience_batch=partial_batches,
            #    pad_id=pad_id,
            #    multiple=multiple,
            #    special_pad=special_pad
            # )
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        # print(f"[TDP] get_experience finished, time taken: {elapsed:.3f} seconds, Columns: {experience_columns}")
        ray.get(self.manager.accumulate_timing.remote("get", float(elapsed)))
        ############### Debug print #####################
        ################################################
        return data_batch, all_indexes

    def all_consumed(self, consumer: str, topic: str = DEFAULT_TOPIC) -> bool:
        """
        Check if the given consumer has consumed all data in the Transfer Dock.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.all_consumed.remote(topic, consumer))

    def all_updated(self, column: str, topic: str = DEFAULT_TOPIC) -> bool:
        """
        Check if all data in the specified column has been updated (filled) in the Transfer Dock.
        """
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.all_updated.remote(topic, column))

    def reset_all(self):
        """Fully reset TD back to post-__init__ state: drop all topics/tables and reset manager state."""
        # NOTE: this removes schemas entirely; add_topic must be called again afterwards.
        ray.get(self.manager.reset_all.remote())
        self.logger.info("TD_Client: Fully reset TensorDock to post-__init__ state (ALL topics dropped).")
    
    def get_metrics(self, topic: str = DEFAULT_TOPIC):
        """Fetch metrics object for a topic."""
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.get_metrics.remote(topic))

    def prefetch_request_index(self, experience_num,topic=DEFAULT_TOPIC):
        return ray.get(self.manager.prefetch_request_index.remote(experience_num,topic))

    def update_metrics(self, key: str = "", value=None, cumulate: bool = False, topic: str = DEFAULT_TOPIC):
        """Update metrics for a topic."""
        if topic is None:
            topic = DEFAULT_TOPIC
        ray.get(self.manager.update_metrics.remote(
            topic, key, value, cumulate=cumulate
        ))

    def create_timing_item(self, name: str) -> None:
        """Create (ensure) a timing item on the manager."""
        ray.get(self.manager.create_timing_item.remote(name))

    def accumulate_timing(self, name: str, seconds: float) -> None:
        """Accumulate elapsed seconds into a timing item on the manager."""
        ray.get(self.manager.accumulate_timing.remote(name, float(seconds)))
    
    def get_timing(self, name: str) -> float:
        """Return a single timing item (seconds)."""
        return ray.get(self.manager.get_timing.remote(name))


    def get_timings(self) -> Dict[str, float]:
        """Return all timing items (a dict of name -> seconds)."""
        return ray.get(self.manager.get_timings.remote())
    
    def reset_timings(self) -> None:
        """Reset all timing items to zero."""
        ray.get(self.manager.reset_timings.remote())

    def get_max_len(self, topic: str = DEFAULT_TOPIC) -> int:
        if topic is None:
            topic = DEFAULT_TOPIC
        return ray.get(self.manager.get_max_len.remote(topic))

def get_tensordock_client(name: str = "TensorDockManager") -> TensorDockClient:
    """
    Get a new TD_Client instance connected to the named TensorDockManager actor.
    This uses Ray's global name registry to locate the manager.
    """
    if name is None:
        name = "TensorDockManager"
    mgr = ray.get_actor(name)
    return TensorDockClient(mgr)