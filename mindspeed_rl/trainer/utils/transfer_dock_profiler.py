# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.


import os
import sys
from typing import List, Dict
import threading
from datetime import datetime, timezone
import inspect
import csv
import glob
import torch
import psutil
import acl

from mindspeed_rl.utils.loggers import Loggers


logger = Loggers("transfer_dock_profiler")


def get_var_memory_size(var):
    if isinstance(var, torch.Tensor):
        return var.element_size() * var.nelement()
    elif isinstance(var, list) and isinstance(var[0], torch.Tensor):
        return sum([element.element_size() * element.nelement()
                    for element in var if isinstance(element, torch.Tensor)])
    if isinstance(var, dict):
        memory_size = 0
        for value in var.values():
            memory_size += get_var_memory_size(value)
        if memory_size > 0:
            return memory_size

    try:
        from pympler import asizeof
        return asizeof.asizeof(var)
    except ImportError:
        return sys.getsizeof(var)


def get_current_time():
    now = datetime.now(tz=timezone.utc)
    return (f"{now.year}/{now.month:02d}/{now.day:02d} "
            f"{now.hour:02d}:{now.minute:02d}:{now.second:02d}.{now.microsecond:06d}")


class TransferDockProfiler:
    """
    TransferDockProfiler is a profiler tools for TransferDock
    """
    def __init__(self, td_instance,
                 profiler_interval_secs: int = 1,
                 profiler_level: int = 2,
                 profiler_file_path: str = 'outputs/td_profiling.log',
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
        self.memory_statistic_lock = threading.Lock()
        self.op_statistic = {
            'put_prompts_experience': 0,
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
        self.put_experience_lock = threading.Lock()
        self.get_experience_lock = threading.Lock()
        self.get_waiting_time = {}
        self.get_waiting_time_lock = threading.Lock()
        self.format_key_pad = 64
        self.split_line = '-' * (self.format_key_pad + 16)
        self.all_consumed_counter = 0
        self.last_profiling_time = get_current_time()
        dir_path = os.path.dirname(self.profiler_file_path)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
        if os.path.exists(self.profiler_file_path):
            os.remove(self.profiler_file_path)
        csv_files = glob.glob(f"{os.path.dirname(self.profiler_file_path)}/*.csv")
        for csv_file in csv_files:
            os.remove(csv_file)
        self.start_profiling_timer()

    def increment_all_consumed_counter(self):
        self.all_consumed_counter += 1

    def is_need_trace_profiling(self):
        return self.all_consumed_counter > 128

    def start_profiling_timer(self):
        threading.Timer(self.profiler_interval_secs, self.interval_task).start()

    def interval_task(self):
        self.last_profiling_time = get_current_time()
        self.output_data('+' * 80)
        self.output_data(f"PROFILING TIME: {self.last_profiling_time}")
        self.output_data('+' * 80)
        self.dump_host_os_information()
        self.dump_device_memory()
        self.dump_memory_statistic()
        self.dump_op_statistic()
        if self.profiler_level >= 1:
            self.dump_get_waiting_time()
        if self.profiler_level >= 2:
            self.dump_custom_statistic()
        self.start_profiling_timer()

    def trace_task(self):
        time_format = "%Y/%m/%d %H:%M:%S.%f"
        begin_time = datetime.strptime(self.last_profiling_time, time_format)
        end_time = datetime.strptime(get_current_time(), time_format)
        between_time = end_time - begin_time
        if between_time.microseconds >= 100000:
            self.interval_task()
            self.all_consumed_counter = 0
        else:
            self.all_consumed_counter = self.all_consumed_counter // 2

    def record_memory_statistic(self, key: str, value: int):
        """
        memory profiling
        """
        with self.memory_statistic_lock:
            if key not in self.memory_statistic:
                self.memory_statistic[key] = value
            else:
                self.memory_statistic[key] += value
            if key.startswith('experience_data_value_'):
                self.memory_statistic['experience_data_total'] += value

    def decrement_memory_statistic(self, key: str, value: int):
        """
        memory profiling
        """
        with self.memory_statistic_lock:
            if key in self.memory_statistic:
                if value <= self.memory_statistic[key]:
                    self.memory_statistic[key] -= value
            if key.startswith('experience_data_value_'):
                self.memory_statistic['experience_data_total'] -= value

    def output_data(self, data: str):
        pass

    def output_csv(self, output_type: str, data: Dict[str, any]):
        file_name = f"{self.profiler_file_path[:-4]}_{output_type}.csv"
        file_exists = os.path.exists(file_name)
        with open(file_name, mode=f"a", newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            items = list(data.items())
            items.insert(0, ("time", get_current_time()))
            data = dict(items)
            if not file_exists:
                writer.writerow(list(data.keys()))
            writer.writerow(list(data.values()))

    def dump_device_memory(self):
        ret = acl.init()
        if ret != 0:
            return
        device_count, ret = acl.rt.get_device_count()
        if ret != 0:
            return

        self.output_data(f"dump device memory information:")
        self.output_data(self.split_line)
        for i in range(device_count):
            ret = acl.rt.set_device(i)
            if ret != 0:
                continue
            free_mem_hbm, total_mem_hbm, ret_hbm = acl.rt.get_mem_info(1)
            if ret_hbm == 0:
                hbm_total = f"  device {i} HBM total".ljust(self.format_key_pad)
                hbm_free = f"  device {i} HBM free".ljust(self.format_key_pad)
                hbm_used = f"  device {i} HBM use".ljust(self.format_key_pad)
                self.output_data(f"{hbm_total} : {total_mem_hbm / (1024 ** 3):.2f} GB")
                self.output_data(f"{hbm_free} : {free_mem_hbm / (1024 ** 3):.2f} GB")
                self.output_data(f"{hbm_used} : {(total_mem_hbm - free_mem_hbm) / (1024 ** 3):.2f} GB")
            acl.rt.reset_device(i)
        acl.finalize()
        self.output_data(self.split_line)

    def dump_host_os_information(self):
        process = psutil.Process(os.getpid())
        process_mem_info = process.memory_info()
        process_cpu_info = process.cpu_percent(interval=5)
        memory_info = psutil.virtual_memory()
        cpu_percent = process.cpu_percent(interval=5)
        self.output_data(f"dump host operation system information:")
        self.output_data(self.split_line)
        td_rss_memory = "  td process rss memory(MB)".ljust(self.format_key_pad)
        td_cpu_percent = "  td process cpu percent".ljust(self.format_key_pad)
        os_total_memory = "  os total memory(GB)".ljust(self.format_key_pad)
        os_available_memory = "  os available memory(GB)".ljust(self.format_key_pad)
        os_used_memory = "  os used memory(GB)".ljust(self.format_key_pad)
        os_memory_percent = "  os memory percent".ljust(self.format_key_pad)
        os_cpu_total_percent = "  os cpu total percent".ljust(self.format_key_pad)
        self.output_data(f"{td_rss_memory} : {process_mem_info.rss / (1024 ** 2):.2f} MB")
        self.output_data(f"{td_cpu_percent} : {process_cpu_info:.2f}%")
        self.output_data(f"{os_total_memory} : {memory_info.total / (1024 ** 3):.2f} GB")
        self.output_data(f"{os_available_memory} : {memory_info.available / (1024 ** 3):.2f} GB")
        self.output_data(f"{os_used_memory} : {memory_info.used / (1024 ** 3):.2f} GB")
        self.output_data(f"{os_memory_percent} : {memory_info.percent}%")
        self.output_data(f"{os_cpu_total_percent} : {cpu_percent}%")
        self.output_data(self.split_line)
        self.output_csv(output_type="host_os",
                        data={
                            "cpu_percent": f"{cpu_percent:.2f}",
                            "memory_used": f"{memory_info.used / (1024 ** 3):.2f}",
                            "process_cpu_percent": f"{process_cpu_info:.2f}",
                            "process_memory_used": f"{process_mem_info.rss / (1024 ** 2):.2f}",
                        })

    def dump_memory_statistic(self):
        with self.memory_statistic_lock:
            total_memory = sum(self.memory_statistic.values())
            self.output_data(f"dump td alloc memory statistic:")
            self.output_data(self.split_line)
            self.output_data(f"  total memory: {total_memory}")
            self.output_data(self.split_line)
            for key, value in self.memory_statistic.items():
                self.output_data(f"  memory {key.ljust(self.format_key_pad - 8)}: {value}")
            self.output_data(self.split_line)
            self.output_csv(output_type="td_memory",
                            data={"total_memory": f"{total_memory / (1024 ** 2):.2f}"})

    def dump_op_statistic(self):
        self.output_data(f"dump operation statistic:")
        self.output_data(self.split_line)
        data_dict = {}
        for key, value in self.op_statistic.items():
            if key == 'put_experience_columns' or key == 'get_experience_columns':
                continue
            self.output_data(f"  operation {key.ljust(self.format_key_pad - 11)}: {value}")
            data_dict[key] = value
            self.op_statistic[key] = 0
        self.output_csv(output_type="op_statistic", data=data_dict)

        with self.put_experience_lock:
            for key, value in self.op_statistic['put_experience_columns'].items():
                self.output_data(f"    put_experience_columns {key.ljust(self.format_key_pad - 26)}: {value}")
        with self.get_experience_lock:
            for key, value in self.op_statistic['get_experience_columns'].items():
                self.output_data(f"    get_experience_columns {key.ljust(self.format_key_pad - 26)}: {value}")
        self.output_data(self.split_line)

    def dump_get_waiting_time(self):
        self.output_data(f"dump get experience sample ready detail:")
        self.output_data(self.split_line)
        time_format = "%Y/%m/%d %H:%M:%S.%f"
        between_time_min = 0.0
        between_time_max = 0.0
        between_time_mean = 0.0
        counter = 0
        with self.get_waiting_time_lock:
            for key, value in self.get_waiting_time.items():
                for record in value:
                    self.output_data(f"  consumer {key.ljust(self.format_key_pad - 10)}: "
                                     f"{record['begin']} - {record['end']}")
                    if record['end'] is None:
                        continue
                    counter += 1
                    start_time = datetime.strptime(record['begin'], time_format)
                    end_time = datetime.strptime(record['end'], time_format)
                    time_difference = end_time - start_time
                    between_time_min = min(between_time_min, time_difference.microseconds)
                    between_time_max = max(between_time_max, time_difference.microseconds)
                    between_time_mean += time_difference.microseconds
        self.output_data(self.split_line)
        if counter > 0:
            between_time_mean /= counter
            self.output_csv(output_type='wait_experience_time',
                            data={
                                "between_time_min": f"{int(between_time_min / 1000)}",
                                "between_time_max": f"{int(between_time_max / 1000)}",
                                "between_time_mean": f"{int(between_time_mean / 1000)}",
                            })

    def do_get_experience_status(self, para: List[str]):
        if len(para) == 1:
            status = self.td_instance.get_experience_status()
        elif len(para) == 2:
            status = self.td_instance.get_experience_status(column=para[1])
        elif len(para) == 3:
            status = self.td_instance.get_experience_status(column=para[1], index=int(para[2]))
        else:
            logger.warning(f"invalid command {para}. usage: get_experience_status [column] [index]")
            return

        self.output_data(f"command: {' '.join(para)}")
        self.output_data(self.split_line)
        self.output_data(f"result:")
        self.output_data(f"{status}")
        self.output_data(self.split_line)

    def do_get_experience_data(self, para: List[str]):
        if len(para) == 1:
            data = self.td_instance.get_experience_data()
        elif len(para) == 2:
            data = self.td_instance.get_experience_data(column=para[1])
        elif len(para) == 3:
            data = self.td_instance.get_experience_data(column=para[1], index=int(para[2]))
        else:
            logger.warning(f"invalid command {para}. usage: get_experience_data [column] [index]")
            return

        self.output_data(f"command: {' '.join(para)}")
        self.output_data(self.split_line)
        self.output_data(f"result:")
        self.output_data(f"{data}")
        self.output_data(self.split_line)

    def parse_command(self, content: str):
        command_list = content.split(' ')
        command_execute_map = {
            'get_experience_status': self.do_get_experience_status,
            'get_experience_data': self.do_get_experience_data,
        }
        if command_list[0] not in command_execute_map:
            self.output_data(f"command {command_list[0]} is unknown")
            return
        command_execute_map[command_list[0]](command_list)

    def dump_custom_statistic(self):
        if self.profiler_control_file is None:
            return
        if not os.path.exists(self.profiler_control_file):
            return

        with open(self.profiler_control_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                self.parse_command(line)

    def increment_put_data_count(self, experience_columns: List[str]):
        with self.put_experience_lock:
            for column in experience_columns:
                if column not in self.op_statistic['put_experience_columns']:
                    self.op_statistic['put_experience_columns'][column] = 0
                self.op_statistic['put_experience_columns'][column] += 1

    def increment_get_data_count(self, experience_columns: List[str]):
        with self.get_experience_lock:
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
        with self.memory_statistic_lock:
            for key in self.memory_statistic:
                if key.startswith('experience_data_value_'):
                    self.memory_statistic[key] = 0

    def record_wait_lock_time_begin(self, consumer: str,
                                    experience_count: int,
                                    experience_columns: List[str]):
        key = f"{consumer}_{experience_count}_[{'/'.join(experience_columns)}]"
        with self.get_waiting_time_lock:
            if key not in self.get_waiting_time:
                self.get_waiting_time[key] = []
            if len(self.get_waiting_time[key]) > 0:
                if (self.get_waiting_time[key][-1]['begin'] is not None and
                        self.get_waiting_time[key][-1]['end'] is None):
                    return
            self.get_waiting_time[key].append({"begin": get_current_time(), "end": None})

    def record_wait_lock_time_end(self, consumer: str,
                                  experience_count: int,
                                  experience_columns: List[str]):
        key = f"{consumer}_{experience_count}_[{'/'.join(experience_columns)}]"
        with self.get_waiting_time_lock:
            if key not in self.get_waiting_time:
                logger.warning(f"not found record wait lock time begin")
            if len(self.get_waiting_time[key]) > 0:
                self.get_waiting_time[key][-1]['end'] = get_current_time()
