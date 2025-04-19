# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.


import os
import sys
from typing import List
import threading
import time
import datetime
import inspect
import torch
import psutil

from mindspeed_rl.utils.loggers import Loggers


logger = Loggers("transfer_dock_profiler")


def get_var_memory_size(var):
    if isinstance(var, torch.Tensor):
        return var.element_size() * var.nelement()
    elif isinstance(var, list):
        return sum([element.element_size() * element.nelement()
                    for element in var if isinstance(element, torch.Tensor)])
    if isinstance(var, dict):
        memory_size = 0
        for value in var.values():
            if isinstance(value, torch.Tensor):
                memory_size += value.element_size() * value.nelement()
            elif isinstance(value, list):
                memory_size += sum([element.element_size() * element.nelement()
                                    for element in value if isinstance(element, torch.Tensor)])
        if memory_size > 0:
            return memory_size

    try:
        from pympler import asizeof
        return asizeof.asizeof(var)
    except ImportError:
        return sys.getsizeof(var)


def get_current_time():
    now = datetime.datetime.now()
    return (f"{now.year}/{now.month:02d}/{now.day:02d} "
            f"{now.hour:02d}:{now.minute:02d}:{now.second:02d}.{now.microsecond:06d}")

class TransferDockProfiler:
    """
    TransferDockProfiler is a profiler tools for TransferDock
    """
    def __init__(self, td_instance,
                 profiler_interval_secs: int = 5,
                 profiler_level: int = 2,
                 profiler_file_path: str = 'td_profiling.log',
                 profiler_control_file: str = '.profiling_ctrl'):
        """TransferDockProfiler initialize

        Args:
            profiler_interval_secs: task schedule interval, seconds
            profiler_level: profiling level, higher number with more detail
            profiler_file_path: if not None, dump data on screen, else write to file
            profiler_control_file: for dynamic control profiler output data
        """
        self.td_instance = td_instance
        self.profiler_interval_secs = profiler_interval_secs
        self.profiler_level = profiler_level
        self.profiler_file_path = profiler_file_path
        self.profiler_control_file = profiler_control_file
        self.memory_statistic = {}
        self.op_statistic = {
            'put_experience': 0,
            'put_experience_columns': {},
            'get_experience': 0,
            'get_experience_columns': {},
            'get_metrics': 0,
            'update_metrics': 0,
            'all_consumed': 0,
            'clear': 0,
            'get_consumer_status': 0,
        }
        self.conflict_lock_time = {}
        self.wait_experience_time = {}
        self.format_key_pad = 64
        self.split_line = '-' * (self.format_key_pad + 16)
        if os.path.exists(self.profiler_file_path):
            os.remove(self.profiler_file_path)
        self.start_profiling_timer()

    def start_profiling_timer(self):
        threading.Timer(self.profiler_interval_secs, self.interval_task).start()

    def interval_task(self):
        self.output_data('+' * 80)
        profiling_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))
        self.output_data(f"PROFILING TIME: {profiling_time}")
        self.output_data('+' * 80)
        self.dump_os_information()
        self.dump_memory_statistic()
        self.dump_op_statistic()
        if self.profiler_level >= 1:
            self.dump_conflict_lock_time()
            self.dump_wait_experience_time()
        if self.profiler_level >= 2:
            self.dump_custom_statistic()
        self.start_profiling_timer()

    def record_memory_statistic(self, key: str, value: int):
        """
        memory profiling
        """
        if key not in self.memory_statistic:
            self.memory_statistic[key] = value
        else:
            self.memory_statistic[key] += value

    def output_data(self, data: str):
        if self.profiler_file_path is None:
            logger.info(data)
        else:
            with open(self.profiler_file_path, 'a') as f:
                f.write(data + '\n')

    def dump_os_information(self):
        process = psutil.Process(os.getpid())
        rss_memory_mb = int(process.memory_info().rss / (1024 * 1024))
        cpu_percent = process.cpu_percent(interval=1)
        self.output_data(f"dump os information:")
        self.output_data(self.split_line)
        memory_head = "  rss memory(MB)".ljust(self.format_key_pad)
        self.output_data(f"{memory_head} : {rss_memory_mb}")
        cpu_head = "  cpu percent".ljust(self.format_key_pad)
        self.output_data(f"{cpu_head} : {cpu_percent}%")
        self.output_data(self.split_line)

    def dump_memory_statistic(self):
        total_memory = sum(self.memory_statistic.values())
        self.output_data(f"dump td alloc memory statistic:")
        self.output_data(self.split_line)
        self.output_data(f"  total memory: {total_memory}")
        self.output_data(self.split_line)
        for key, value in self.memory_statistic.items():
            self.output_data(f"  memory {key.ljust(self.format_key_pad - 8)}: {value}")
        self.output_data(self.split_line)

    def dump_op_statistic(self):
        self.output_data(f"dump operation statistic:")
        self.output_data(self.split_line)
        for key, value in self.op_statistic.items():
            if key == 'put_experience_columns' or key == 'get_experience_columns':
                continue
            self.output_data(f"  operation {key.ljust(self.format_key_pad - 11)}: {value}")

        for key, value in self.op_statistic['put_experience_columns'].items():
            self.output_data(f"    put_experience_columns {key.ljust(self.format_key_pad - 26)}: {value}")
        for key, value in self.op_statistic['get_experience_columns'].items():
            self.output_data(f"    get_experience_columns {key.ljust(self.format_key_pad - 26)}: {value}")
        self.output_data(self.split_line)

    def dump_conflict_lock_time(self):
        self.output_data(f"dump get experience conflict detail:")
        self.output_data(self.split_line)
        for key, value in self.conflict_lock_time.items():
            for record in value:
                self.output_data(f"  consumer {key.ljust(self.format_key_pad - 10)}: "
                                 f"{record['begin']} - {record['end']}")
        self.output_data(self.split_line)

    def dump_wait_experience_time(self):
        self.output_data(f"dump wait experience detail:")
        self.output_data(self.split_line)
        for key, value in self.wait_experience_time.items():
            for record in value:
                self.output_data(f"  wait experience {key.ljust(self.format_key_pad - 17)}: "
                                 f"{record['begin']} - {record['end']}")

    def _command_dispatch(self, content: str):
        command_list = content.split(' ')
        if command_list[0] == 'get_experience_data_status_by_column':
            if len(command_list) != 2:
                logger.warning(f"invalid command {content}. usage: get_experience_data_status_by_column column")
                return
            status_column = self.td_instance.get_experience_data_status_by_column(command_list[1])
            self.output_data(f"command: {content}")
            self.output_data(f"experience_data_status: {status_column}")

        if command_list[0] == 'get_experience_data_by_column':
            if len(command_list) != 2:
                logger.warning(f"invalid command {content}. usage: get_experience_data_by_column column")
                return
            data_column = self.td_instance.get_experience_data_by_column(command_list[1])
            self.output_data(f"command: {content}")
            self.output_data(f"experience_data: {data_column}")

    def dump_custom_statistic(self):
        if self.profiler_control_file is None:
            return
        if not os.path.exists(self.profiler_control_file):
            return

        with open(self.profiler_control_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                self._command_dispatch(line)

    def increment_put_data_count(self, experience_columns: List[str]):
        for column in experience_columns:
            if column not in self.op_statistic['put_experience_columns']:
                self.op_statistic['put_experience_columns'][column] = 0
            self.op_statistic['put_experience_columns'][column] += 1

    def increment_get_data_count(self, experience_columns: List[str]):
        for column in experience_columns:
            if column not in self.op_statistic['get_experience_columns']:
                self.op_statistic['get_experience_columns'][column] = 0
            self.op_statistic['get_experience_columns'][column] += 1

    def increment_remote_caller(self):
        current_frame = inspect.currentframe()
        function_name = current_frame.f_back.f_code.co_name
        if function_name not in self.op_statistic:
            self.op_statistic[function_name] = 0
            print(f"set call increment_remote_caller {function_name}")
        self.op_statistic[function_name] += 1

    def clear_experience_data_statistic(self):
        for key in self.memory_statistic:
            if key.startswith('experience_data_value_'):
                self.memory_statistic[key] = 0

    def record_wait_time_begin(self, single_column: str):
        if single_column not in self.wait_experience_time:
            self.wait_experience_time[single_column] = []
        self.wait_experience_time[single_column].append({"begin": get_current_time(), "end": None})

    def record_wait_time_end(self, single_column: str):
        if single_column not in self.wait_experience_time:
            logger.warning(f"not found record wait time begin")
            return
        last_record = self.wait_experience_time[single_column][-1]
        if 'begin' not in last_record and 'end' not in last_record:
            logger.warning(f"not found last record wait time begin and end")
            return
        last_record['end'] = get_current_time()

    def record_wait_lock_time_begin(self, consumer: str):
        if consumer not in self.conflict_lock_time:
            self.conflict_lock_time[consumer] = []
        self.conflict_lock_time[consumer].append({"begin": get_current_time(), "end": None})

    def record_wait_lock_time_end(self, consumer: str):
        self.conflict_lock_time[consumer][-1]['end'] = get_current_time()
