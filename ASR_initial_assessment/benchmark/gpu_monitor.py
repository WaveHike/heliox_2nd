"""Observed peak of a worker's process-tree compute memory on one physical GPU."""

import ctypes as c
import json
import math
import os
import threading
import time
from pathlib import Path


class _ProcessInfoV2(c.Structure):
    # Exact ABI of nvmlDeviceGetComputeRunningProcesses_v2 in nvml.h.
    _fields_ = [
        ("pid", c.c_uint),
        ("usedGpuMemory", c.c_ulonglong),
        ("gpuInstanceId", c.c_uint),
        ("computeInstanceId", c.c_uint),
    ]


class _NVMLDevice:
    def __init__(self, uuid):
        self.lib = c.CDLL("libnvidia-ml.so.1")
        self.lib.nvmlErrorString.argtypes = [c.c_int]
        self.lib.nvmlErrorString.restype = c.c_char_p
        self.lib.nvmlDeviceGetHandleByUUID.argtypes = [c.c_char_p, c.POINTER(c.c_void_p)]
        self.query = self.lib.nvmlDeviceGetComputeRunningProcesses_v2
        self.query.argtypes = [c.c_void_p, c.POINTER(c.c_uint), c.POINTER(_ProcessInfoV2)]
        self._check(self.lib.nvmlInit_v2())
        self.handle = c.c_void_p()
        try:
            self._check(self.lib.nvmlDeviceGetHandleByUUID(uuid.encode("ascii"), c.byref(self.handle)))
        except Exception:
            self.close()
            raise

    def _check(self, code):
        if code:
            reason = self.lib.nvmlErrorString(code).decode("utf-8", errors="replace")
            raise OSError("NVML error {} ({})".format(code, reason))

    def process_memory(self):
        capacity = 16
        while True:
            count = c.c_uint(capacity)
            rows = (_ProcessInfoV2 * capacity)()
            status = self.query(self.handle, c.byref(count), rows)
            if status == 7:  # NVML_ERROR_INSUFFICIENT_SIZE; process count can change.
                capacity = max(count.value + 4, 2 * capacity)
                continue
            self._check(status)
            break
        unavailable = c.c_ulonglong(-1).value  # NVML_VALUE_NOT_AVAILABLE
        return [(p.pid, None if p.usedGpuMemory == unavailable else p.usedGpuMemory)
                for p in rows[:count.value]]

    def close(self):
        self._check(self.lib.nvmlShutdown())


class GPUMonitor:
    """Sample after load, across warmup and inference, until context exit."""

    def __init__(self, path, gpu_uuid, interval_ms=20):
        if not math.isfinite(interval_ms) or interval_ms <= 0:
            raise ValueError("interval_ms must be finite and positive")
        self.path = Path(path)
        self.gpu_uuid = gpu_uuid
        self.root_pid = os.getpid()
        self.peak_mib = None
        self.measurement = {
            "backend": "nvml_process_tree", "unit": "MiB", "target_interval_ms": interval_ms,
            "observed_interval_ms": None, "num_samples": 0, "num_invalid_samples": 0,
            "sampling_log": self.path.name, "other_compute_pids": [],
        }
        self._interval = interval_ms / 1000
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._failure = None
        self._thread = threading.Thread(target=self._run, name="nvml-process-tree")

    def __enter__(self):
        self._thread.start()
        self._ready.wait()
        if self._failure is not None:
            self._thread.join()
            raise self._failure
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        self._thread.join()
        if self._failure is not None:
            raise self._failure

    def _sample(self, device, startup_error):
        row = {
            "monotonic_ns": time.monotonic_ns(), "gpu_uuid": self.gpu_uuid,
            "pids": [], "pid_bytes": {}, "other_compute_pids": [], "total_bytes": None,
            "valid": False, "error": startup_error,
        }
        if startup_error is not None:
            return row
        try:
            import psutil
            children = psutil.Process(self.root_pid).children(recursive=True)
            tree = {self.root_pid}.union(child.pid for child in children)
            row["pids"] = sorted(tree)
            pid_bytes = row["pid_bytes"]
            foreign = set()
            for pid, used in device.process_memory():
                if pid in tree:
                    # Ambiguous duplicate entries cannot define a unique process total.
                    if pid in pid_bytes and pid_bytes[pid] != used:
                        raise ValueError("Conflicting NVML entries for PID {}".format(pid))
                    pid_bytes[pid] = used
                else:
                    foreign.add(pid)
            row["other_compute_pids"] = sorted(foreign)
            if not pid_bytes:
                raise ValueError("No worker-tree compute PID found on target GPU")
            if None in pid_bytes.values():
                raise ValueError("NVML reported unavailable process memory")
            row["total_bytes"] = sum(pid_bytes.values())
            row["valid"] = True
        except Exception as error:
            row["error"] = "{}: {}".format(type(error).__name__, error)
        return row

    def _run(self):
        device = None
        startup_error = None
        first_ns = None
        foreign_pids = set()
        peak_bytes = 0
        try:
            try:
                device = _NVMLDevice(self.gpu_uuid)
            except (OSError, AttributeError, ValueError) as error:
                startup_error = "{}: {}".format(type(error).__name__, error)
            with self.path.open("w", encoding="utf-8", buffering=1) as log:
                while True:
                    final = self._stop.is_set()
                    row = self._sample(device, startup_error)
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    foreign_pids.update(row["other_compute_pids"])
                    self.measurement["num_samples"] += 1
                    if row["valid"]:
                        peak_bytes = max(peak_bytes, row["total_bytes"])
                    else:
                        self.measurement["num_invalid_samples"] += 1
                    now_ns = row["monotonic_ns"]
                    if first_ns is None:
                        first_ns = now_ns
                    self._ready.set()
                    if final:
                        break
                    # Subtract sampling and logging time from the requested period.
                    delay = self._interval - (time.monotonic_ns() - now_ns) / 1e9
                    self._stop.wait(max(0, delay))
            self.measurement["other_compute_pids"] = sorted(foreign_pids)
            count = self.measurement["num_samples"]
            if count > 1:
                self.measurement["observed_interval_ms"] = (now_ns - first_ns) / (count - 1) / 1e6
            if self.measurement["num_invalid_samples"] == 0:
                self.peak_mib = peak_bytes / 2**20
        except BaseException as error:
            self._failure = error
        finally:
            try:
                if device is not None:
                    device.close()
            except Exception as error:
                self._failure = error
            finally:
                self._ready.set()
