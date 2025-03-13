#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd.2023-2025. All rights reserved.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reversed.
import sys
from unittest.mock import MagicMock
from datetime import timedelta

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from mindspeed_llm import megatron_adaptor
import megatron
from megatron.core import mpu
from megatron.core.optimizer import get_megatron_optimizer, OptimizerConfig
from megatron.core.models.gpt import GPTModel
from megatron.training.training import get_model
from megatron.training.checkpointing import load_checkpoint
from megatron.training.arguments import validate_args
from megatron.training.checkpointing import load_args_from_checkpoint
from megatron.training.global_vars import set_global_variables
from megatron.training.initialize import _set_random_seed, _init_autoresume, _initialize_tp_communicators
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.transformer.spec_utils import import_module
from megatron.training import get_args
from megatron.training.arguments import core_transformer_config_from_args
from mindspeed_llm.training.arguments import parse_args_decorator
from mindspeed_llm.training.initialize import _compile_dependencies

from mindspeed_rl.models.rollout.vllm_engine import VLLMInferEngine
from mindspeed_rl.workers import MegatronShardingManager
from mindspeed_rl.config_cls import MegatronConfig
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.utils import parse_args_from_config
from mindspeed_rl.utils.utils import seed_all

logger = Loggers().logger

MODEL_PATH = "/data/for_dt/weights/Qwen2.5-7B-mg"
TOKENIZER_TYPE = "PretrainedFromHF"
TOKENIZER_PATH = "/data/for_dt/weights/Qwen2.5-7B"
TRAIN_TP = 4
TRAIN_PP = 2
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
    training_config={'model': 'qwen25-7b', 'use_fused_rmsnorm': True, 'use_mcore_models': True,
                     'sequence_parallel': True, 'use_flash_attn': True, 'use_mc2': True,
                     'no_masked_softmax_fusion': True, 'attention_softmax_in_fp32': True,
                     'no_gradient_accumulation_fusion': True, 'use_fused_swiglu': True,
                     'use_fused_rotary_pos_emb': True, 'bf16': True, 'use_distributed_optimizer': True,
                     'tokenizer_type': TOKENIZER_TYPE, 'tokenizer_name_or_path': TOKENIZER_PATH, 'global_batch_size': 2,
                     'seq_length': 512, 'save_interval': 10000,
                     'train_iters': 1000, 'distributed_backend': 'nccl', 'no_shared_storage': True,
                     'variable_seq_lengths': True, 'micro_batch_size': 1, 'tensor_model_parallel_size': TRAIN_TP,
                     'pipeline_model_parallel_size': TRAIN_PP, 'lr': '1e-7', 'lr_decay_style': 'constant',
                     'min_lr': 0.0, 'weight_decay': 0.0, 'lr_warmup_fraction': 0.0, 'clip_grad': 10000.0,
                     'adam_beta1': 0.9, 'adam_beta2': 0.999, 'initial_loss_scale': 4096, 'finetune': True,
                     'load': MODEL_PATH, 'save': './ckpt', 'no_load_optim': True, 'no_load_rng': True},
    model_config={
        'qwen25-7b': {'use_mcore_models': True, 'num_layers': 28, 'hidden_size': 3584, 'ffn_hidden_size': 18944,
                      'num_attention_heads': 28, 'rotary_base': 1000000, 'max_position_embeddings': 32768,
                      'make_vocab_size_divisible_by': 1, 'padded_vocab_size': 152064,
                      'untie_embeddings_and_output_weights': True, 'add_qkv_bias': True, 'disable_bias_linear': True,
                      'group_query_attention': True, 'num_query_groups': 4, 'attention_dropout': 0.0,
                      'init_method_std': '0.01', 'hidden_dropout': 0.0, 'adam_beta1': 0.9, 'adam_beta2': 0.95,
                      'position_embedding_type': 'rope', 'normalization': 'RMSNorm', 'use_fused_rmsnorm': True,
                      'swiglu': True, 'use_flash_attn': True, 'use_mc2': True, 'no_masked_softmax_fusion': True,
                      'attention_softmax_in_fp32': True, 'no_gradient_accumulation_fusion': True,
                      'use_fused_swiglu': True, 'use_fused_rotary_pos_emb': True, 'bf16': True}}
)

model_config_mock = MagicMock()
model_config_mock.num_hidden_layers = 28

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

baseline_results = [
    torch.tensor([220, 16, 13, 44514, 264, 23831, 9968, 25, 362, 9314, 9968, 374, 7565, 369, 20337, 1661, 2820, 13, 1084, 374, 2989, 311, 24057, 264, 8045, 315, 15298, 504, 678, 279, 3607, 5203, 11, 2670, 25322, 11, 23880, 11, 4361, 40836, 11, 15651, 27796, 11, 323, 9314, 49027, 13, 34006, 15233, 15298, 11, 30605, 658, 20987, 11, 323, 26541, 14713, 315, 12021, 323, 13163,
                 382, 17, 13, 32818, 15502, 25, 28800, 6961, 5702, 374, 2989, 369, 20337, 1661, 2820, 13, 70615, 369, 518, 3245, 220, 18, 15, 4420, 315, 23193, 20052, 7968, 10158, 1429, 2849, 315, 279, 2003, 13, 1096, 646, 2924, 7488, 1741, 438, 11435, 11, 98638, 11, 32062, 11, 23380, 11, 476, 894, 1008, 5702, 429, 5221, 697, 4746, 4379, 705, 323, 3643, 498, 36297, 15750, 382]),
    torch.tensor([576, 2326, 6028, 7987, 525, 2518, 11, 6303, 11, 323, 13753, 13, 4220, 7987, 525, 6509, 6028, 1576, 807, 4157, 387, 3465, 553, 26792, 1008, 7987, 3786, 13, 12090, 11, 807, 525, 279, 16266, 369, 6825, 678, 1008, 7987, 1526, 264, 1882, 2598, 1894, 26792, 13, 3197, 498, 6514, 1378, 6028, 7987, 3786,
                 11, 498, 633, 264, 14246, 1894, 13, 1752, 3110, 11, 26792, 2518, 323, 6303, 6696, 498, 24932, 11, 26792, 6303, 323, 13753, 6696, 498, 6176, 11, 323, 26792, 13753, 323, 2518, 6696, 498, 18575, 13, 3216, 34171, 1493, 14246, 7987, 448, 279, 6028, 7987, 11, 498, 646, 1855, 264, 6884, 2088, 315, 7987, 13]),
    torch.tensor([1527, 19124, 374, 279, 6770, 4982, 315, 4925, 323, 374, 23415, 315, 2326, 1186, 6618, 18730, 25, 462, 34411, 11, 25793, 25610, 11, 323, 56578, 13, 1298, 34411, 323, 25793, 25610, 525, 1730, 304, 279, 61507, 315, 279, 19124, 11, 1393, 56578, 26507, 2163, 279, 61507, 304, 4802, 5866, 476, 42954, 13, 576, 1372, 315, 462, 34411, 304, 458, 19124, 26569,
                 1181, 24510, 1372, 323, 1181, 11483, 9569, 13, 576, 1372, 315, 25793, 25610, 646, 13289, 11, 7086, 10000, 311, 2155, 68451, 18523, 315, 279, 1852, 2392, 13, 576, 56578, 525, 47191, 11430, 323, 525, 8480, 369, 279, 11483, 5888, 315, 279, 19124, 13, 576, 5944, 315, 458, 19124, 374, 3545, 15251, 553, 264, 13549, 9027, 279, 61507, 323, 279, 26507, 287, 56578, 13]),
]


def gpt_model_provider(pre_process, post_process):
    """
    Builds the model.

    If you set the use_mcore_models to True, it will return the mcore GPT model and if not the legacy GPT model.

    Args:
        pre_process (bool, optional): Set to true if you need to compute embedings. Defaults to True.
        post_process (bool, optional): Set to true if you need to want to compute output logits/loss.
        Defaults to True.


    Returns:
        Union[GPTModel, megatron.legacy.model.GPTModel]: The returned model
    """
    args = get_args()

    logger.info('building GPT model ...')
    # Experimental loading arguments from configs
    config = core_transformer_config_from_args(args)

    if args.spec is not None:
        transformer_layer_spec = import_module(args.spec)
    else:
        transformer_layer_spec = get_gpt_layer_local_spec(
            args.num_experts, args.moe_grouped_gemm)

    model = GPTModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        seq_len_interpolation_factor=args.rotary_seq_len_interpolation_factor
    )

    return model


def initialize_megatron(
        extra_args_provider=None,
        args_defaults=None,
        ignore_unknown_args=False,
        allow_no_cuda=False,
        skip_mpu_initialization=False,
        config=None,
):
    """Set global variables, initialize distributed, and
    set autoresume and random seeds.
    `allow_no_cuda` should not be set unless using megatron for cpu only
    data processing. In general this arg should not be set unless you know
    what you are doing.
    Returns a function to finalize distributed env initialization
    (optionally, only when args.lazy_mpu_init == True)
    """
    if args_defaults is None:
        args_defaults = {}

    if not allow_no_cuda:
        if not torch.cuda.is_available():
            raise ValueError("Megatron requires CUDA.")

    origin_sys_argv = sys.argv
    sys.argv = [sys.argv[0]]
    parse_args_from_config(config)
    parse_args = parse_args_decorator(megatron.training.arguments.parse_args)
    args = parse_args(extra_args_provider, ignore_unknown_args)
    sys.argv = origin_sys_argv

    if args.use_checkpoint_args or args_defaults.get("use_checkpoint_args", False):
        if args.load is None:
            raise ValueError(
                "--use-checkpoints-args requires --load argument.")
        load_args_from_checkpoint(args)

    validate_args(args, args_defaults)

    set_global_variables(args)

    if args.use_deter_comp:
        seed_all(args.seed)
        logger.info("deterministic computing is applied for npu.")

    # torch.distributed initialization
    def finish_mpu_init():
        args = get_args()
        # Pytorch distributed.
        _initialize_distributed()

        # Random seeds for reproducibility.
        if args.rank == 0:
            logger.info("> setting random seeds to {} ...".format(args.seed))
        _set_random_seed(args.seed, args.data_parallel_random_init)

    if skip_mpu_initialization:
        return None

    args = get_args()
    if args.lazy_mpu_init:
        args.use_cpu_initialization = True
        # delayed initialization of DDP-related stuff
        # We only set basic DDP globals
        mpu.set_tensor_model_parallel_world_size(
            args.tensor_model_parallel_size)
        # and return function for external DDP manager
        # to call when it has DDP initialized
        mpu.set_tensor_model_parallel_rank(args.rank)
        return finish_mpu_init
    else:
        # Megatron's MPU is the master. Complete initialization right away.
        finish_mpu_init()

        # Autoresume.
        _init_autoresume()

        # Compile dependencies.
        _compile_dependencies()

        if args.tp_comm_overlap:
            _initialize_tp_communicators()

        # No continuation function
        return None


def _initialize_distributed():
    """Initialize torch.distributed and core model parallel."""
    args = get_args()

    device_count = torch.cuda.device_count()
    if torch.distributed.is_initialized():
        if args.rank == 0:
            logger.info(
                "torch distributed is already initialized, skipping initialization...")
        args.rank = torch.distributed.get_rank()
        args.world_size = torch.distributed.get_world_size()
    else:
        if args.rank == 0:
            logger.info("> initializing torch distributed...")
        # Manually set the device ids.
        if device_count > 0:
            device = args.rank % device_count
            if args.local_rank is not None:
                if args.local_rank != device:
                    raise ValueError(
                        "expected local-rank to be the same as rank % device-count.")
            else:
                args.local_rank = device
            torch.cuda.set_device(device)
        # Call the init process
        torch.distributed.init_process_group(
            backend=args.distributed_backend,
            world_size=args.world_size,
            rank=args.rank,
            timeout=timedelta(minutes=args.distributed_timeout_minutes),
        )

    # Set the tensor model-parallel, pipeline model-parallel, and
    # data-parallel communicators.
    if device_count > 0:
        if mpu.model_parallel_is_initialized():
            logger.info("model parallel is already initialized")
        else:
            mpu.initialize_model_parallel(
                args.tensor_model_parallel_size,
                args.pipeline_model_parallel_size,
                args.virtual_pipeline_model_parallel_size,
                args.pipeline_model_parallel_split_rank,
                context_parallel_size=args.context_parallel_size,
                expert_model_parallel_size=args.expert_model_parallel_size,
                distributed_timeout_minutes=args.distributed_timeout_minutes,
                nccl_communicator_config_path=args.nccl_communicator_config_path,
                order='tp-cp-ep-dp-pp' if not args.use_tp_pp_dp_mapping else 'tp-pp-dp',
            )
            if args.rank == 0:
                logger.info(
                    f"> initialized tensor model parallel with size "
                    f"{mpu.get_tensor_model_parallel_world_size()}"
                )
                logger.info(
                    f"> initialized pipeline model parallel with size "
                    f"{mpu.get_pipeline_model_parallel_world_size()}"
                )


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

        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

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
            parallel_state=mpu,
            inference_engine=self.inference_engine,
            optimizer=self.optimizer,
            optimizer_offload=True,
            grad_offload=False,
            enable_validate=False
        )
        torch.cuda.empty_cache()

    def generate_sequence(self, prompts):
        # encode tokens
        input_ids = self.tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")[
            "input_ids"].tolist()

        # sharding and generate
        self.sharding_manager.reshard_to_infer_mode()
        outputs = self.inference_engine.generate_sequences(idx_list=input_ids)[
            0]
        self.sharding_manager.reshard_to_train_mode()
        return outputs

    def validate_results(self, outputs, baselines):
        rank = torch.distributed.get_rank()
        match_result = 0
        for output, baseline in zip(outputs, baselines):
            if rank == 0:
                print(f"Rank:{rank},>>>token_ids>>>:{output}")
            if torch.all(torch.eq(output, baseline)):
                match_result += 1
            text = self.tokenizer.decode(
                output,
                skip_special_tokens=True,  # 去除填充符等特殊token
                clean_up_tokenization_spaces=True
            )
            print(f"Rank:{rank},>>>response>>>:{text}")

        if match_result != len(outputs):
            raise ValueError(
                f"{match_result}/{len(outputs)} responses match baseline at Rank: {rank}")


if __name__ == "__main__":
    test_actor = TestActor()
    outputs = test_actor.generate_sequence(prompt_list)
    test_actor.validate_results(outputs, baseline_results)
