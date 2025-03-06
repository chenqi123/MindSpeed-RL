# Copyright (c) 2024, HUAWEI CORPORATION.  All rights reserved.
import random
from abc import ABC
from functools import partial

import torch

from torch.utils.data import DataLoader
from typing import Callable, Dict, List

from mindspeed_rl.models.loss.base_loss_func import BaseLossFunc
from mindspeed_rl.models.loss.loss_func_factory import LossFuncFactory
from mindspeed_rl.utils.utils import append_to_dict, get_tune_attention_mask, generate_mask, generate_position_ids


class BaseTrainingEngine(ABC):

    def __init__(
            self,
            model,
            optimizer=None,
            opt_param_scheduler=None,
            beta: float = 0,
            mini_batch_size: int = 1,
            epochs: int = 1,
            shuffle_mini_batch: bool = False,
            stage: str = None,
            kl_ctrl: float = 0.0,
            clip_ratio: float = 0.1,
            role: str = None,
            micro_batch_size: int = 1,
            forward_backward_func: Callable = None,
            **kwargs):
        self.forward_backward_func = forward_backward_func
        self.micro_batch_size = micro_batch_size
        self.model = model
        self.optimizer = optimizer
        self.opt_param_scheduler = opt_param_scheduler
        self.beta = beta
        self.mini_batch_size = mini_batch_size
        self.epochs = epochs
        self.shuffle_mini_batch = shuffle_mini_batch
        self.stage = stage
        self.role = role
        self.kl_ctrl = kl_ctrl
        self.clip_ratio = clip_ratio
        self.loss_func: BaseLossFunc = LossFuncFactory.get_instance(self.stage, self.role)
        self.kwargs = kwargs

    @staticmethod
    def _split_batches(batch: Dict, batch_size: int, shuffle_mini_batch: bool, dim: int = 0) -> List[Dict]:
        batches = []
        null_batch_dict = {}
        for kwarg, tensors in batch.items():
            if isinstance(tensors, torch.Tensor):
                for index, tensor in enumerate(torch.split(tensors, batch_size, dim)):
                    if index >= len(batches):
                        batches.append({})
                    batches[index][kwarg] = tensor
            else:
                null_batch_dict[kwarg] = None
        [batch_dict.update(null_batch_dict) for batch_dict in batches]

        return random.shuffle(batches) if shuffle_mini_batch else batches

    def forward_backward_batch(self, batch: Dict[str, torch.Tensor], forward_only: bool = False):
        """
        We assume:
        - The model takes input: (input_ids, attention_mask, position_ids). No rmpad for the input
        - The communication shape is (total_nnz_pad_to_sp // tp_size, 1, hidden_size) if sequence parallel is enabled
        """
        batches = self._split_batches(batch, batch_size=self.micro_batch_size,
                                      shuffle_mini_batch=self.shuffle_mini_batch)
        n_micro_batch = len(batches)
        seq_len = batches[0]['input_ids'].shape[1]

        self.loss_func.add_loss_meta_info(self.get_loss_meta_func())

        def forward_step(batch_iter, model):
            """
            Performs a forward pass and computes the loss.
            Called during each utils iteration.
            """
            input_ids, attention_mask, position_ids, process_batch = self.get_forward_batch_info(batch_iter)
            output = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
            return output, partial(self.loss_func.compute_loss, batch=process_batch, forward_only=forward_only)

        # batch should be a list of batches inside micro-batches
        # TODO the use of critic/reward's decoder_seq_length filed？ critic 还有配置collect_non_loss_data=forward_only
        losses_reduced = self.forward_backward_func(
            forward_step_func=forward_step,
            data_iterator=iter(batches),
            model=self.model,
            num_microbatches=n_micro_batch,
            seq_length=seq_len,  # unused when variable_seq_lengths
            micro_batch_size=self.micro_batch_size,  # unused when variable_seq_lengths
            forward_only=forward_only,
            collect_non_loss_data=forward_only,
        )
        return losses_reduced

    def get_loss_meta_func(self) -> Dict:
        return {}

    def get_forward_batch_info(self, batch_iter):
        batch = next(batch_iter)
        input_ids = batch['input_ids']
        attention_mask_1d = generate_mask(input_ids, batch['prompt_length'] + batch['response_length']).to(
            input_ids.device)
        position_ids = torch.tensor(generate_position_ids(input_ids)).to(input_ids.device)
        attention_mask = get_tune_attention_mask(attention_mask_1d)
        return input_ids, attention_mask, position_ids, batch

    def post_process_forward_backward_output(self, output: [torch.Tensor],
                                             batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError("Subclasses must implement this method.")

    def forward(self, data: DataLoader) -> torch.Tensor:
        data = next(iter(data))
        for k, v in data.items():
            if v is not None:
                data[k] = v.to(next(self.model[0].parameters()).device)
        for model_module in self.model:
            model_module.eval()
        with torch.no_grad():
            output = self.forward_backward_batch(data, forward_only=True)
            return self.post_process_forward_backward_output(output=output, batch=data)

    def update(self, data: DataLoader, kl_ctrl=None):
        self.kl_ctrl = kl_ctrl
        metrics = {}
        batch = next(iter(data))
        for k, v in batch.items():
            if v is not None:
                batch[k] = v.to(next(self.model[0].parameters()).device)
        mini_batches = self._split_batches(batch, batch_size=self.mini_batch_size,
                                           shuffle_mini_batch=self.shuffle_mini_batch, dim=0)
        for model_module in self.model:
            model_module.train()
        for _ in range(self.epochs):
            for mini_batch in mini_batches:
                for model_chunk in self.model:
                    model_chunk.zero_grad_buffer()
                self.optimizer.zero_grad()
                metric_micro_batch = self.forward_backward_batch(mini_batch)
                update_successful, grad_norm, num_zeros_in_grad = self.optimizer.step()

                if update_successful:
                    increment = self.mini_batch_size
                    self.opt_param_scheduler.step(increment=increment)

                for metric in metric_micro_batch:
                    append_to_dict(metrics, metric)  # append the metric from this micro-batch to global metrics.

            # add empty cache after each compute
            torch.cuda.empty_cache()

        return metrics
