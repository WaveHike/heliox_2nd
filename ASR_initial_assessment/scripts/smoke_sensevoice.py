"""Run four independent dev WAVs. Invoke as python -m scripts.smoke_sensevoice."""
import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch
import yaml

from benchmark.adapters.sensevoice import SenseVoiceAdapter
from benchmark.gpu_monitor import GPUMonitor
from benchmark.normalization import normalize
from benchmark.result_io import write_json
from benchmark.runner import PROJECT, environment
from benchmark.timing import timed_transcribe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=PROJECT / "config/model_registry.yaml")
    parser.add_argument("--precision", choices=("fp16", "fp32"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    registry = yaml.safe_load(args.registry.read_text())
    cfg = dict(registry["defaults"])
    cfg.update(registry["models"]["sensevoice_small"], requested_precision=args.precision)
    env = environment(cfg["device"])
    adapter = SenseVoiceAdapter()
    rows = []
    report = dict(environment=env, rows=rows, precision=args.precision)
    report["cuda_allocated_before"] = torch.cuda.memory_allocated()
    try:
        with torch.inference_mode():
            report["runtime"] = adapter.load(cfg)
            monitor = GPUMonitor(args.output / "gpu_memory.jsonl", env["gpu_uuid"])
            with monitor:
                for name in ("official_zh.wav", "warmup/01.wav", "warmup/03.wav", "warmup/05.wav"):
                    with wave.open(str(PROJECT / "development/sensevoice" / name)) as w:
                        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768
                    clean, elapsed = timed_transcribe(adapter, samples, 16000)
                    rows.append(dict(file=name, audio_duration=len(samples) / 16000, inference_time=elapsed,
                                     hypothesis_raw=adapter.raw_text, hypothesis=clean, hypothesis_norm=normalize(clean)))
            report.update(peak_mib=monitor.peak_mib, memory_measurement=monitor.measurement)
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        adapter.close()
        report["cuda_allocated_after_close"] = torch.cuda.memory_allocated()
        write_json(args.output / "smoke.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
