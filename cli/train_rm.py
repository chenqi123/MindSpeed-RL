# Copyright (c) 2024, HUAWEI CORPORATION.  All rights reserved.
import time
import logging
import torch
import hydra
from omegaconf import OmegaConf
from pathlib import Path

import mindspeed_llm
from megatron.core import mpu
from megatron.core.utils import get_model_config
from megatron.training.checkpointing import save_checkpoint
from megatron.training.training import evaluate_and_print_results
from megatron.training.tokenizer import build_tokenizer
from megatron.training import get_args, get_timers, get_train_valid_test_num_samples, one_logger_utils
from megatron.training.utils import get_batch_on_this_cp_rank
from mindspeed_llm.training.initialize import set_jit_fusion_options
from mindspeed_rl.datasets.reward_dataset import PreferenceDataset, build_preference_data_loader
from mindspeed_rl.datasets.utils import build_train_valid_test_datasets, print_rank_0, print_datetime
from mindspeed_rl.trainer.utils.initialize import initialize_megatron
from mindspeed_rl.trainer.orm_trainer import ORMTrainer
from mindspeed_rl.config_cls.megatron_config import MegatronConfig
from mindspeed_rl.models.models import rm_model_provider

logger = logging.getLogger(__name__)
_TRAIN_START_TIME = time.time()


def train(args):
    timers = get_timers()
    model_type = None
    process_non_loss_data_func = None

    set_jit_fusion_options()
    synchronize_start_time()
    print_rank_0('time to initialize megatron (seconds): {:.3f}'.format(time.time() - _TRAIN_START_TIME))
    app_metrics = {'app_start_time': round(_TRAIN_START_TIME * 1000.0),
                   'app_model_init_start_time': round(_TRAIN_START_TIME * 1000.0)}
    from megatron.training.training import setup_model_and_optimizer
    # Model, optimizer, and learning rate.
    timers('model-and-optimizer-setup', log_level=0).start(barrier=True)
    app_metrics['app_build_optimizer_start_time'] = one_logger_utils.get_timestamp_in_ms()

    model, optimizer, opt_param_scheduler = setup_model_and_optimizer(rm_model_provider, model_type)

    timers('model-and-optimizer-setup').stop()
    print_datetime('after model, optimizer, and learning rate '
                   'scheduler are built')
    app_metrics['app_build_optimizer_finish_time'] = one_logger_utils.get_timestamp_in_ms()
    config = get_model_config(model[0])
    # Print setup timing.
    print_rank_0('done with setup ...')
    timers.log(['model-and-optimizer-setup'], barrier=True)

    # Data stuff.
    app_metrics['app_build_dataiters_start_time'] = one_logger_utils.get_timestamp_in_ms()
    timers('train/valid/test-data-iterators-setup', log_level=0).start(barrier=True)

    # Backward compatibility, assume fixed batch size.
    if args.iteration > 0 and args.consumed_train_samples == 0:
        args.consumed_train_samples = args.iteration * args.global_batch_size
    if args.iteration > 0 and args.consumed_valid_samples == 0:
        if args.train_samples is None:
            args.consumed_valid_samples = (args.iteration // args.eval_interval) * \
                args.eval_iters * args.global_batch_size

    # build tokenizer
    tokenizer = build_tokenizer(args)

    # Build datasets.
    train_ds, valid_ds, test_ds = None, None, None
    parent_path = Path(args.data_path[0]).parent
    bin_files = list(parent_path.glob("*.bin"))
    if len(bin_files) > 0:
        train_val_test_num_samples = get_train_valid_test_num_samples()
        train_ds, valid_ds, test_ds = build_train_valid_test_datasets(data_prefix=args.data_path,
                                                                      splits_string=args.split,
                                                                      seq_length=args.seq_length,
                                                                      train_valid_test_num_samples=train_val_test_num_samples,
                                                                      seed=args.seed,
                                                                      dataset_cls=PreferenceDataset,
                                                                      args=args)
    # Build data_loder.
    train_dataloader = build_preference_data_loader(args, train_ds, args.consumed_train_samples, tokenizer=tokenizer, parallel_state=mpu)
    if args.skip_train:
        valid_dataloader = build_preference_data_loader(args, valid_ds, 0, tokenizer=tokenizer, parallel_state=mpu)
    else:
        valid_dataloader = build_preference_data_loader(args, valid_ds, args.consumed_valid_samples, tokenizer=tokenizer, parallel_state=mpu)
    test_dataloader = build_preference_data_loader(args, test_ds, 0, tokenizer=tokenizer, parallel_state=mpu)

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

    # Print setup timing.
    print_rank_0('done with setup ...')
    timers.log(['train/valid/test-data-iterators-setup'], barrier=True)

    # configure Trainer

    from mindspeed_llm.training import train
    megatron_modules = {
        'train_func': train,
        'parallel_state': mpu,
        'save_checkpoint_func': save_checkpoint,
        'evaluate_fun': evaluate_and_print_results,
        'batch_cp_func': get_batch_on_this_cp_rank
    }
    trainer = ORMTrainer(
        args=args,
        model=model,
        optimizer=optimizer,
        scheduler=opt_param_scheduler,
        train_data_iterator=iter(train_dataloader) if train_dataloader else None,
        valid_data_iterator=iter(valid_dataloader) if valid_dataloader else None,
        test_data_iterator_list=[iter(test_dataloader)] if test_dataloader else [None],
        process_non_loss_data_func=process_non_loss_data_func,
        model_config=config,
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
    parallel_config = config.reward

    OmegaConf.set_struct(model_config, False)
    OmegaConf.set_struct(training_config, False)
    OmegaConf.set_struct(parallel_config, False)

    training_config = OmegaConf.merge(training_config, parallel_config)

    training_config_dict = OmegaConf.to_container(training_config, resolve=True)
    model_config_dict = OmegaConf.to_container(model_config, resolve=True)
    training_config_dict = replace_keys(training_config_dict)

    megatron_config = MegatronConfig(training_config_dict, model_config_dict)

    return megatron_config


@hydra.main(config_path='../configs', config_name='orm_trainer_llama32_1b', version_base=None)
def main(config):
    megatron_config = separate_config_and_parse_args(config)
    initialize_megatron(config=megatron_config)
    args = get_args()
    train(args)


if __name__ == '__main__':
    main()
