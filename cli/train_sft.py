# Copyright (c) 2024, HUAWEI CORPORATION.  All rights reserved.
import time
import logging

import torch
import hydra
from omegaconf import OmegaConf

import mindspeed_llm
from megatron.core import mpu
from megatron.core.utils import get_model_config
from megatron.training.checkpointing import save_checkpoint
from megatron.training.training import evaluate_and_print_results, setup_model_and_optimizer
from megatron.training.tokenizer import build_tokenizer
from megatron.training import get_args, print_rank_0, get_timers, get_train_valid_test_num_samples, one_logger_utils
from megatron.training.utils import get_batch_on_this_cp_rank

from mindspeed_llm.training.initialize import set_jit_fusion_options
from mindspeed_llm.training.utils import generate_actual_seq_len

from mindspeed_rl.trainer.utils.initialize import initialize_megatron
from mindspeed_rl.trainer.sft_trainer import SFTTrainer
from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.datasets.sft_dataset import SFTDataset,build_sft_data_loader,build_data_iter
from mindspeed_rl.datasets.utils import build_train_valid_test_datasets, print_datetime
from mindspeed_rl.models.models import gpt_model_provider


logger = logging.getLogger(__name__)
_TRAIN_START_TIME = time.time()


def train(args):
    timers = get_timers()
    model_type = None
    forward_step = None
    process_non_loss_data_func = None

    # Sets up necessary configurations and logging.

    set_jit_fusion_options()
    synchronize_start_time()
    print_rank_0('time to initialize megatron (seconds): {:.3f}'.format(time.time() - _TRAIN_START_TIME))
    app_metrics = {}
    app_metrics['app_start_time'] = round(_TRAIN_START_TIME * 1000.0)
    app_metrics['app_model_init_start_time'] = round(_TRAIN_START_TIME * 1000.0)

    # Model, optimizer, and learning rate.
    timers('model-and-optimizer-setup', log_level=0).start(barrier=True)
    app_metrics['app_build_optimizer_start_time'] = one_logger_utils.get_timestamp_in_ms()
    model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
        gpt_model_provider, model_type)
    timers('model-and-optimizer-setup').stop()
    print_datetime('after model, optimizer, and learning rate '
                   'scheduler are built')
    app_metrics['app_build_optimizer_finish_time'] = one_logger_utils.get_timestamp_in_ms()
    model_arch_config = get_model_config(model[0])

    # Data stuff.
    app_metrics['app_build_dataiters_start_time'] = one_logger_utils.get_timestamp_in_ms()
    timers('train/valid/test-data-iterators-setup', log_level=0).start(
        barrier=True)

    # build tokenizer
    tokenizer = build_tokenizer(args)

    # build dataset
    train_valid_test_num_samples = get_train_valid_test_num_samples()
    train_dataset, valid_dataset, test_dataset = build_train_valid_test_datasets(data_prefix=args.data_path,
                                                                                 splits_string=args.split,
                                                                                 seq_length=args.seq_length + args.num_nextn_predict_layers,
                                                                                 train_valid_test_num_samples=train_valid_test_num_samples,
                                                                                 seed=args.seed,
                                                                                 dataset_cls=SFTDataset,
                                                                                 tokenizer=tokenizer,
                                                                                 args=args)

    # Backward compatibility, assume fixed batch size.
    if args.iteration > 0 and args.consumed_train_samples == 0:
        assert args.train_samples is None, \
            'only backward compatiblity support for iteration-based training'
        args.consumed_train_samples = args.iteration * args.global_batch_size
    if args.iteration > 0 and args.consumed_valid_samples == 0:
        if args.train_samples is None:
            args.consumed_valid_samples = (args.iteration // args.eval_interval) * \
                                          args.eval_iters * args.global_batch_size

    #  build_dataloader
    train_dataloader = build_sft_data_loader(args, train_dataset, args.consumed_train_samples, tokenizer=tokenizer, parallel_state=mpu)
    if args.skip_train:
        valid_dataloader = build_sft_data_loader(args, valid_dataset, 0, tokenizer=tokenizer, parallel_state=mpu)
    else:
        valid_dataloader = build_sft_data_loader(args, valid_dataset, args.consumed_valid_samples, tokenizer=tokenizer, parallel_state=mpu)
    test_dataloader = build_sft_data_loader(args, test_dataset, 0, tokenizer=tokenizer, parallel_state=mpu)

    # Flags to know if we need to do training/validation/testing.
    do_train = train_dataloader is not None and args.train_iters > 0
    do_valid = valid_dataloader is not None and args.eval_iters > 0
    do_test = test_dataloader is not None and args.eval_iters > 0
    flags = torch.tensor(
        [int(do_train), int(do_valid), int(do_test)],
        dtype=torch.long, device='cuda')

    torch.distributed.broadcast(flags, 0)

    args.do_train = getattr(args, "do_train", False) or flags[0].item()
    args.do_valid = getattr(args, "do_valid", False) or flags[1].item()
    args.do_test = getattr(args, "do_test", False) or flags[2].item()

    # build data_iterator
    train_data_iterator = []
    valid_data_iterator = []
    test_data_iterator_list = []
    if args.virtual_pipeline_model_parallel_size is not None:
        for i in range(len(model)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            train_data_iterator.append(build_data_iter(train_dataloader, args.dataloader_type))
            valid_data_iterator.append(build_data_iter(valid_dataloader, args.dataloader_type))
            test_data_iterator_list.append(build_data_iter(test_dataloader, args.dataloader_type))
    else:
        train_data_iterator = build_data_iter(train_dataloader, args.dataloader_type)
        valid_data_iterator = build_data_iter(valid_dataloader, args.dataloader_type)
        test_data_iterator = build_data_iter(test_dataloader, args.dataloader_type)
        test_data_iterator_list = [test_data_iterator]

    timers('train/valid/test-data-iterators-setup').stop()
    print_datetime('after dataloaders are built')
    app_metrics['app_build_dataiters_finish_time'] = one_logger_utils.get_timestamp_in_ms()

    # Track if training is enabled. Can only be done once args.do_train is assigned after dataloader is built.
    one_logger_utils.track_config_flags(args.train_iters, args.skip_train, args.do_train,
                                        args.do_valid, args.do_test, args.dataloader_type,
                                        args.retro_project_dir, args.retro_cyclic_train_iters)

    # Print setup timing.
    print_rank_0('done with setup ...')
    timers.log(['model-and-optimizer-setup',
                'train/valid/test-data-iterators-setup'], barrier=True)

    # configure Trainer
    from mindspeed_llm.training import train as llm_train
    megatron_modules = {
        'train_func': llm_train,
        'parallel_state': mpu,
        'save_checkpoint_func': save_checkpoint,
        'evaluate_fun': evaluate_and_print_results,
        "generate_seq_len_fun": generate_actual_seq_len,
        'batch_cp_func': get_batch_on_this_cp_rank
    }

    trainer = SFTTrainer(
        args=args,
        model=model,
        optimizer=optimizer,
        train_data_iterator=train_data_iterator,
        valid_data_iterator=valid_data_iterator,
        test_data_iterator_list=test_data_iterator_list,
        scheduler=opt_param_scheduler,
        process_non_loss_data_func=process_non_loss_data_func,
        model_config=model_arch_config,
        **megatron_modules
    )

    trainer.train()



def synchronize_start_time():
    """Synchronize training start time across all distributed processes."""
    global _TRAIN_START_TIME
    start_time_tensor = torch.tensor([_TRAIN_START_TIME], dtype=torch.float, device='cuda')
    torch.distributed.all_reduce(start_time_tensor, op=torch.distributed.ReduceOp.MIN)
    _TRAIN_START_TIME = start_time_tensor.item()


def replace_keys(config_dict):
    return {key.replace('-', '_'): value for key, value in config_dict.items()}


def separate_config_and_parse_args(config):
    model_config = config.model
    training_config = config.training
    parallel_config = config.sft

    OmegaConf.set_struct(model_config, False)
    OmegaConf.set_struct(training_config, False)
    OmegaConf.set_struct(parallel_config, False)

    training_config = OmegaConf.merge(training_config, parallel_config)

    training_config_dict = OmegaConf.to_container(training_config, resolve=True)
    model_config_dict = OmegaConf.to_container(model_config, resolve=True)
    training_config_dict = replace_keys(training_config_dict)

    megatron_config = MegatronConfig(training_config_dict, model_config_dict)

    return megatron_config


@hydra.main(config_path='../configs', config_name='sft_trainer_llama2_7b', version_base=None)
def main(config):
    megatron_config = separate_config_and_parse_args(config)
    initialize_megatron(config=megatron_config)
    args = get_args()
    train(args)


if __name__ == '__main__':
    main()
