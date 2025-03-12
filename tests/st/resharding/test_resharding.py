#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd.2023-2025. All rights reserved.
import os
import torch
import torch.nn as nn
from unittest.mock import MagicMock

from transformers import AutoTokenizer
from mindspeed_llm import megatron_adaptor
from mindspeed_rl.models.rollout.vllm_engine import VLLMInferEngine
from megatron.core import parallel_state
from megatron.core.optimizer import get_megatron_optimizer, OptimizerConfig
from megatron.training.training import get_model
from megatron.training.checkpointing import load_checkpoint
from mindspeed_rl.workers import MegatronShardingManager
from cli.megatron_model_initialize import gpt_model_provider, initialize_megatron
from mindspeed_rl.config_cls import MegatronConfig

MODEL_PATH = "/data/for_dt/weights/Qwen2.5-Math-7B-mg"
TOKENIZER_TYPE = "PretrainedFromHF"
TOKENIZER_PATH = "/data/for_dt/weights/Qwen2.5-Math-7B"
TRAIN_TP = 4
TRAIN_PP = 1
TRAIN_EP = 1
INFER_TP = 2
INFER_PP = 1
INFER_EP = 1

sampling_config = {
    "num_completions": 1,
    "logprobs": 1,
    "max_tokens": 128,
    "best_of": 1,
    "top_p": 1.0,
    "top_k": 1,
    "min_p": 0.01,
    "temperature": 0.0,
    "detokenize": False,
    "num_beams": 1,
}

megatron_config = MegatronConfig(
    training_config={'model': 'qwen25-7b', 'use_fused_rmsnorm': True, 'use_mcore_models': True, 'sequence_parallel': True, 'use_flash_attn': True, 'use_mc2': True, 'no_masked_softmax_fusion': True, 'attention_softmax_in_fp32': True, 'no_gradient_accumulation_fusion': True, 'use_fused_swiglu': True, 'use_fused_rotary_pos_emb': True, 'bf16': True, 'use_distributed_optimizer': True, 'tokenizer_type': TOKENIZER_TYPE, 'tokenizer_name_or_path': TOKENIZER_PATH, 'global_batch_size': 2, 'seq_length': 512, 'save_interval': 10000,
                     'train_iters': 1000, 'distributed_backend': 'nccl', 'no_shared_storage': True, 'variable_seq_lengths': True, 'micro_batch_size': 1, 'tensor_model_parallel_size': TRAIN_TP, 'pipeline_model_parallel_size': TRAIN_PP, 'lr': '1e-7', 'lr_decay_style': 'constant', 'min_lr': 0.0, 'weight_decay': 0.0, 'lr_warmup_fraction': 0.0, 'clip_grad': 10000.0, 'adam_beta1': 0.9, 'adam_beta2': 0.999, 'initial_loss_scale': 4096, 'finetune': True, 'load': MODEL_PATH, 'save': './ckpt', 'no_load_optim': True, 'no_load_rng': True},
    model_config={'qwen25-7b': {'use_mcore_models': True, 'num_layers': 28, 'hidden_size': 3584, 'ffn_hidden_size': 18944, 'num_attention_heads': 28, 'rotary_base': 1000000, 'max_position_embeddings': 32768, 'make_vocab_size_divisible_by': 1, 'padded_vocab_size': 152064, 'untie_embeddings_and_output_weights': True, 'add_qkv_bias': True, 'disable_bias_linear': True, 'group_query_attention': True, 'num_query_groups': 4, 'attention_dropout': 0.0,
                                'init_method_std': '0.01', 'hidden_dropout': 0.0, 'adam_beta1': 0.9, 'adam_beta2': 0.95, 'position_embedding_type': 'rope', 'normalization': 'RMSNorm', 'use_fused_rmsnorm': True, 'swiglu': True, 'use_flash_attn': True, 'use_mc2': True, 'no_masked_softmax_fusion': True, 'attention_softmax_in_fp32': True, 'no_gradient_accumulation_fusion': True, 'use_fused_swiglu': True, 'use_fused_rotary_pos_emb': True, 'bf16': True}}
)

optimizer_config = OptimizerConfig()
optimizer_config.lr = 1e-7
optimizer_config.lr_decay_style = "constant"
optimizer_config.min_lr = 0.0
optimizer_config.weight_decay = 0.0
optimizer_config.lr_warmup_fraction = 0.0
optimizer_config.clip_grad = 10000.0
optimizer_config.adam_beta1 = 0.9
optimizer_config.adam_beta2 = 0.999
optimizer_config.initial_loss_scale = 4096

prompt_list = [
    "Give three tips for staying healthy.",
    "What are the three primary colors?",
    "Describe the structure of an atom."
]


class TestActor():
    def __init__(self):
        initialize_megatron(config=megatron_config)
        actor_module = get_model(gpt_model_provider, None)
        if isinstance(actor_module, nn.ModuleList):
            actor_module = [actor_module[0]]
        self.model = actor_module
        self.optimizer = get_megatron_optimizer(optimizer_config, self.model, None,
                                                None, 1.0)
        load_checkpoint(actor_module, self.optimizer, None)
        model_config_mock = MagicMock()
        model_config_mock.num_hidden_layers = 28

        self.inference_engine = VLLMInferEngine(
            tokenizer_name_or_path=TOKENIZER_PATH,
            train_tensor_parallel_size=TRAIN_TP,
            train_pipeline_parallel_size=TRAIN_PP,
            train_expert_parallel_size=TRAIN_EP,
            infer_tensor_parallel_size=INFER_TP,
            infer_pipeline_parallel_size=INFER_PP,
            infer_expert_parallel_size=INFER_EP,
            sampling_config=sampling_config,
            max_num_seqs=16,
            max_model_len=4096,
            dtype="bfloat16",
            gpu_memory_utilization=0.6,
            trust_remote_code=True,
            megatron_config=megatron_config
        )

        self.sharding_manager = MegatronShardingManager(
            megatron_model=self.model,
            model_config=model_config_mock,
            infer_tensor_parallel_size=INFER_TP,
            infer_pipeline_parallel_size=INFER_PP,
            infer_expert_parallel_size=INFER_EP,
            num_layer_list=None,
            tp_split_expert=False,
            parallel_state=parallel_state,
            inference_engine=self.inference_engine,
            optimizer=self.optimizer,
            optimizer_offload=True,
            grad_offload=False,
            enable_validate=False
        )
        torch.cuda.empty_cache()

    def generate_sequence(self, prompt_list):
        # encode tokens
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
        input_ids = tokenizer(prompt_list, padding=True, truncation=True, return_tensors="pt")[
            "input_ids"].tolist()

        # sharding and generate
        self.sharding_manager.reshard_to_infer_mode()
        outputs = self.inference_engine.generate_sequences(idx_list=input_ids)[
            0]
        self.sharding_manager.reshard_to_train_mode()

        # print output in text
        for output in outputs:
            text = tokenizer.decode(
                output,
                skip_special_tokens=True,  # 去除填充符等特殊token
                clean_up_tokenization_spaces=True
            )
            print(">>>response>>>:", text)


if __name__ == "__main__":
    test_actor = TestActor()
    test_actor.generate_sequence(prompt_list)
