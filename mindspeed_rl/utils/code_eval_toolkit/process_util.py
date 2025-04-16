# Copyright (c) 2024, Huawei Technologies Co., Ltd.  All rights reserved.
import os
import signal
import subprocess
import threading
import time
import resource
from queue import Queue
from typing import List, Dict

import fcntl


# Copyright (c) 2024, Huawei Technologies Co., Ltd.  All rights reserved.
class ExecuteResult:
    def __init__(self, is_timeout: bool, exit_code: int, stdout: str, stderr: str, compile=True):
        self.is_timeout = is_timeout
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.compile = compile


MAX_BYTES_PER_READ = 1024 * 1024 * 1024
SLEEP_BETWEEN_READS = 100


# Copied from codehub: CodeGeneration_and_ExecutionVerify:check/src/safe_subprocess/__init__.py
class ProcessUtil:

    # 针对linux系统
    @classmethod
    def set_nonblocking(cls, reader):
        fd = reader.fileno()
        fl = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, fl | os.O_NONBLOCK)

    @classmethod
    def run(cls,
            args: List[str], timeout_ms: int = 15, max_output_size: int = MAX_BYTES_PER_READ,
            env=None, input_data=None
            ) -> ExecuteResult:
        """
        Runs the given program with arguments. After the timeout elapses, kills the process
        and all other processes in the process group. Captures at most max_output_size bytes
        of stdout and stderr each, and discards any output beyond that.
        """
        p = subprocess.Popen(
            args,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            bufsize=MAX_BYTES_PER_READ,
        )

        def write_input(process, data, queue):
            try:
                process.stdin.write(data.encode())
                process.stdin.flush()
                # 由于stdin.close()出现卡死情况，因此拉子线程进行close
                process.stdin.close()
                queue.put((None, None))
            except Exception as e:
                queue.put((process.poll(), e))

        # 创建一个线程来执行写入操作
        queue = Queue()
        write_thread = threading.Thread(target=write_input, daemon=True, args=(p, input_data, queue))
        write_thread.start()
        max_iterations = timeout_ms / SLEEP_BETWEEN_READS
        for _ in range(int(max_iterations)):
            if not write_thread.is_alive():
                break
            time.sleep(SLEEP_BETWEEN_READS / 1000)
        if write_thread.is_alive() or queue.empty():
            if write_thread.is_alive():
                write_thread.join(timeout=0)
            return ExecuteResult(is_timeout=True, exit_code=-1, stdout="", stderr="")
        exit_code, write_exception = queue.get()
        if exit_code is None and write_exception is not None:
            # 1）写入操作失败，但是子进程已退出，说明代码片段不依赖stdin，任然可以继续运行
            # 2）写入操作失败，但是子进程仍未退出（exit_code 为None），说明进程间通信出现问题，应该停止代码片段运行。
            return ExecuteResult(is_timeout=False, exit_code=-1, stdout="", stderr=str(write_exception))

        # for linux
        cls.set_nonblocking(p.stdout)
        cls.set_nonblocking(p.stderr)

        # We sleep for 0.1 seconds in each iteration.
        max_iterations = timeout_ms / SLEEP_BETWEEN_READS
        stdout_saved_bytes = []
        stderr_saved_bytes = []
        stdout_bytes_read = 0
        stderr_bytes_read = 0

        for _ in range(int(max_iterations)):
            this_stdout_read = p.stdout.read(MAX_BYTES_PER_READ)
            this_stderr_read = p.stderr.read(MAX_BYTES_PER_READ)
            # this_stdout_read and this_stderr_read may be None if stdout or stderr
            # are closed. Without these checks, test_close_output fails.
            if this_stdout_read is not None and stdout_bytes_read < max_output_size:
                stdout_saved_bytes.append(this_stdout_read)
                stdout_bytes_read += len(this_stdout_read)
            if this_stderr_read is not None and stderr_bytes_read < max_output_size:
                stderr_saved_bytes.append(this_stderr_read)
                stderr_bytes_read += len(this_stderr_read)
            if exit_code is not None:
                break
            else:
                exit_code = p.poll()
                if exit_code is not None:
                    if stdout_bytes_read == 0 and exit_code == 0:
                        # 子进程正常退出，但是没有读到数据，可能有异常，日志标志出来。
                        print(
                            f"Get nothing after running code: stdout: {stdout_bytes_read}, stderr: {stderr_bytes_read}")
                    # 子进程已经结束，但是可能还有数据在管道中，所以需要继续读取
                    continue
            time.sleep(SLEEP_BETWEEN_READS / 1000)

        try:
            # for linux sys
            process_group_id = os.getpgid(p.pid)
            # Kills the process group. Without this line, test_fork_once fails.
            os.killpg(process_group_id, signal.SIGKILL)
        except Exception:
            pass

        try:
            p.wait(timeout=timeout_ms / 1000)
        except subprocess.TimeoutExpired:
            print(f"Failed to kill subprocess {p.pid}")
        is_timeout = exit_code is None
        exit_code = exit_code if exit_code is not None else -1
        stdout = b"".join(stdout_saved_bytes).decode("utf-8", errors="ignore")
        stderr = b"".join(stderr_saved_bytes).decode("utf-8", errors="ignore")
        # remove tailing new line
        if len(stdout) > 0 and stdout[-1:] == "\n":
            stdout = stdout[:-1]
        if len(stderr) > 0 and stderr[-1:] == "\n":
            stderr = stderr[:-1]

        # 显式关闭 stdout 和 stderr 管道
        p.stdout.close()
        p.stderr.close()

        return ExecuteResult(is_timeout=is_timeout, exit_code=exit_code, stdout=stdout, stderr=stderr)

    @classmethod
    def compile(cls, compile_cmd):
        # 使用编译器编译代码
        try:
            result = subprocess.run(
                compile_cmd,
                check=True,
                capture_output=True,
                text=True
            )
            return ExecuteResult(is_timeout=False, exit_code=result.returncode,
                                 stdout=result.stdout, stderr=result.stderr)
        except subprocess.CalledProcessError as e:
            return ExecuteResult(is_timeout=False, exit_code=e.returncode,
                                 stdout=e.stdout, stderr=e.stderr, compile=False)

    @classmethod
    def set_resource_limits(cls, limits: Dict):
        mem = limits.get('memory')
        if mem is not None and mem > 0:
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        # To add process limit
