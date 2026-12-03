"""Shared four-WAV development smoke; defaults to SenseVoice for existing callers."""
import argparse
import importlib
import json
import wave
from pathlib import Path

import numpy as np
import torch
import yaml

from benchmark.gpu_monitor import GPUMonitor
from benchmark.normalization import normalize
from benchmark.result_io import experiment_directory, fingerprint, result_directory, write_json
from benchmark.runner import PROJECT, environment, file_hash
from benchmark.timing import timed_transcribe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=("sensevoice_small", "whisper_large_v3", "whisper_small", "whisper_large_v3_turbo", "whisper_medium", "whisper_base", "whisper_tiny", "paraformer_zh", "paraformer_aishell2", "wenet_conformer", "zipformer_transducer"), default="sensevoice_small")
    parser.add_argument("--registry", type=Path, default=PROJECT / "config/model_registry.yaml")
    parser.add_argument("--precision", choices=("fp16", "fp32"), required=True)
    parser.add_argument("--output-root", type=Path, default=PROJECT / "results")
    args = parser.parse_args()
    registry = yaml.safe_load(args.registry.read_text())
    cfg = dict(registry["defaults"])
    cfg.update(registry["models"][args.model_id], requested_precision=args.precision)
    env = environment(cfg["device"])
    names = ("official_zh.wav", "warmup/01.wav", "warmup/03.wav", "warmup/05.wav")
    if args.model_id in ("whisper_large_v3", "whisper_small", "whisper_large_v3_turbo", "whisper_medium", "whisper_base", "whisper_tiny", "paraformer_zh", "paraformer_aishell2", "wenet_conformer", "zipformer_transducer"):
        names = (*names[:3], "pilot/12.wav")
    inputs = {name: file_hash(PROJECT / "development/sensevoice" / name) for name in names}
    sources = [Path(__file__).resolve(), *sorted((PROJECT / "benchmark").rglob("*.py"))]
    code = {p.relative_to(PROJECT).as_posix(): file_hash(p) for p in sources}
    experiment_id = fingerprint([cfg, env, inputs, code])
    directory = result_directory(args.output_root, args.model_id, "smoke", args.precision)
    with experiment_directory(directory, experiment_id):
        run_smoke(directory, cfg, env, names, experiment_id)


def run_smoke(directory, cfg, env, names, experiment_id):
    module, cls = cfg["adapter"].split(":")
    adapter = getattr(importlib.import_module(module), cls)()
    rows = []
    report = dict(environment=env, rows=rows, precision=cfg["requested_precision"], experiment_id=experiment_id)
    report["cuda_allocated_before"] = torch.cuda.memory_allocated()
    monitor = None
    try:
        with torch.inference_mode():
            report["runtime"] = adapter.load(cfg)
            windows = []
            if report["runtime"]["backend"] == "openai-whisper":
                def observe_encoder(module, inputs, output):
                    windows.append({"input_dtype": str(inputs[0].dtype), "output_dtype": str(output.dtype),
                                    "mel_frames": inputs[0].shape[-1], "n_mels": inputs[0].shape[-2]})
                adapter.engine.encoder.register_forward_hook(observe_encoder)
            if cls == "WeNetAdapter":
                def observe_wenet(module, inputs, output):
                    windows.append(dict(input_frames=inputs[0].shape[1], valid_frames=inputs[1].item(),
                                        output_frames=output[0].shape[1], input_dtype=str(inputs[0].dtype),
                                        output_dtype=str(output[0].dtype), finite=bool(output[0].isfinite().all())))
                adapter.engine.encoder.register_forward_hook(observe_wenet)
            if cls == "ParaformerAdapter":
                def observe_frames(module, inputs, output):
                    windows.append(dict(input_frames=inputs[0].shape[1], valid_frames=inputs[1].item(),
                                        output_frames=output[1].item(), input_dtype=str(inputs[0].dtype),
                                        output_dtype=str(output[0].dtype), finite=bool(output[0].isfinite().all())))
                def observe_decoder(module, inputs, output):
                    windows[-1].update(decoder_input_dtype=str(inputs[0].dtype), logits_dtype=str(output[0].dtype))
                adapter.engine.model.encoder.register_forward_hook(observe_frames)
                adapter.engine.model.decoder.register_forward_hook(observe_decoder)
            monitor = GPUMonitor(directory / "gpu_memory.jsonl", env["gpu_uuid"])
            with monitor:
                for name in names:
                    with wave.open(str(PROJECT / "development/sensevoice" / name)) as w:
                        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768
                    windows.clear()
                    clean, elapsed = timed_transcribe(adapter, samples, 16000)
                    rows.append(dict(file=name, audio_duration=len(samples) / 16000, inference_time=elapsed,
                                     hypothesis_raw=adapter.raw_text, hypothesis=clean, hypothesis_norm=normalize(clean)))
                    if cls == "ParaformerAdapter":
                        # Pinned WavFrontend: 25 ms frames, 10 ms shift, snip_edges, LFR stride 6.
                        fbank = 1 + (len(samples) - 400) // 160
                        stride = 1 if cfg["checkpoint_id"].endswith("aishell2-vocab5212-pytorch") else 6
                        rows[-1].update(samples=len(samples), expected_lfr_frames=(fbank + stride - 1) // stride,
                                        encoder_calls=list(windows))
                    elif cls == "ZipformerAdapter":
                        rows[-1].update(samples=adapter.input_samples, token_timestamps=adapter.timestamps)
                    elif cls == "WeNetAdapter":
                        rows[-1].update(samples=adapter.input_samples, feature_frames=adapter.feature_frames,
                                        encoder_calls=list(windows))
                    elif windows:
                        rows[-1].update(encoder_windows=list(windows), segment_seeks=[
                            s["seek"] for s in adapter.segments], segment_ends=[s["end"] for s in adapter.segments])
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        if monitor is not None:
            report.update(peak_mib=monitor.peak_mib, memory_measurement=monitor.measurement)
        adapter.close()
        report["cuda_allocated_after_close"] = torch.cuda.memory_allocated()
        write_json(directory / "smoke.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
