import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark import gpu_monitor, timing


class TimingTest(unittest.TestCase):
    def test_wall_time_starts_after_sync_and_ends_after_decoding_sync(self):
        clock = [0.0]

        class Adapter:
            def synchronize(self):
                clock[0] += 2.0

            def transcribe(self, waveform, sample_rate):
                assert waveform == [0.25] and sample_rate == 16000
                clock[0] += 5.0
                return "氦氧"

        with patch.object(timing.time, "perf_counter", side_effect=lambda: clock[0]):
            self.assertEqual(timing.timed_transcribe(Adapter(), [0.25], 16000), ("氦氧", 7.0))


class GPUMonitorTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / "gpu_memory.jsonl"

    def read_rows(self):
        return [json.loads(row) for row in self.log.read_text().splitlines()]

    def test_tree_peak_uses_simultaneous_values_and_unique_related_pids(self):
        root = os.getpid()
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.terminate)
        mib = 2**20
        foreign_a = max(root, child.pid) + 100
        foreign_b = foreign_a + 1
        before = [(root, 8*mib), (child.pid, 1*mib), (child.pid, 1*mib), (foreign_a, 100*mib)]
        after = [(root, 1*mib), (child.pid, 7*mib), (foreign_b, 100*mib)]
        with patch.object(gpu_monitor, "_NVMLDevice") as device:
            device.return_value.process_memory.side_effect = [before, after]
            with gpu_monitor.GPUMonitor(self.log, "GPU-test", 60000) as monitor:
                pass
        rows = self.read_rows()
        self.assertEqual([r["total_bytes"] for r in rows], [9*mib, 8*mib])
        self.assertEqual(rows[0]["pid_bytes"], {str(root): 8*mib, str(child.pid): mib})
        self.assertTrue(all(r["gpu_uuid"] == "GPU-test" and r["valid"] for r in rows))
        self.assertEqual(monitor.peak_mib, 9.0)
        self.assertEqual(monitor.measurement["num_samples"], len(rows))
        self.assertEqual(monitor.measurement["other_compute_pids"], [foreign_a, foreign_b])
        observed_ms = (rows[1]["monotonic_ns"] - rows[0]["monotonic_ns"]) / 1e6
        self.assertEqual(monitor.measurement["observed_interval_ms"], observed_ms)

    def test_partial_missing_reports_null_peak_and_retains_valid_samples(self):
        root = os.getpid()
        for missing in ([(root, None)], [(root + 100000, 23)], OSError("NVML unavailable")):
            with self.subTest(missing=missing), patch.object(gpu_monitor, "_NVMLDevice") as device:
                device.return_value.process_memory.side_effect = [[(root, 8192)], missing]
                with gpu_monitor.GPUMonitor(self.log, "GPU-test", 60000) as monitor:
                    pass
                first, last = self.read_rows()
                self.assertEqual(first["total_bytes"], 8192)
                self.assertFalse(last["valid"])
                self.assertIsNone(last["total_bytes"])
                self.assertTrue(last["error"])
                self.assertIsNone(monitor.peak_mib)

    def test_unavailable_nvml_records_reason_and_allows_inference(self):
        with patch.object(gpu_monitor, "_NVMLDevice", side_effect=OSError("driver unavailable")):
            with gpu_monitor.GPUMonitor(self.log, "GPU-test") as monitor:
                pass
        self.assertIsNone(monitor.peak_mib)
        self.assertTrue(all("driver unavailable" in r["error"] for r in self.read_rows()))

    @unittest.skipUnless(os.environ.get("BENCHMARK_TEST_GPU_UUID"), "set UUID for live NVML/CUDA test")
    def test_live_gpu_allocation_is_observed_and_sync_completes(self):
        import torch
        import time

        uuid = os.environ["BENCHMARK_TEST_GPU_UUID"]
        # Formal monitoring starts with the model already resident on the GPU.
        resident = torch.ones(1, device="cuda:0")
        timing.synchronize_device(resident.device)
        with gpu_monitor.GPUMonitor(self.log, uuid) as monitor:
            allocation = torch.full((32*1024*1024,), 1, dtype=torch.uint8, device="cuda:0")
            timing.synchronize_device("cuda:0")
            time.sleep(0.12)
        rows = self.read_rows()
        self.assertEqual(allocation[0].item(), 1)
        self.assertTrue(all(r["valid"] for r in rows), rows)
        self.assertGreaterEqual(len(rows), 3)
        self.assertGreaterEqual(monitor.peak_mib, 32)
        self.assertIn(str(os.getpid()), rows[-1]["pid_bytes"])
        self.assertEqual(monitor.peak_mib, max(r["total_bytes"] for r in rows) / 2**20)
