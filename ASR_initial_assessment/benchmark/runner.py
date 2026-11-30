"""Offline batch-one benchmark. Use python -m benchmark.runner --help."""
import argparse
import hashlib
import importlib
import importlib.metadata as packages
import json
import multiprocessing
import os
import platform
import random
import subprocess
import sys
import traceback
import wave
from multiprocessing.reduction import DupFd
from pathlib import Path

import numpy as np
import yaml

from benchmark.dataset import load_audio, load_manifest, load_pilot_manifest
from benchmark.gpu_monitor import GPUMonitor
from benchmark.normalization import normalize
from benchmark.result_io import (append_record, experiment_directory, fingerprint, model_summary,
                                 records, result_directory, write_json)
from benchmark.scoring import score
from benchmark.timing import timed_transcribe
from config.metrics import summarize_run

PROJECT = Path(__file__).resolve().parents[1]
FROZEN = PROJECT / "manifests/heliox1_benchmark_v1.jsonl"
DATA = PROJECT.parent / "dataset/processed/heliox_data_processed_b1_16k_mono"
METRICS = {"overall_cer", "macro_depth_cer", "worst_depth_cer", "std_depth_cer",
           "rtf", "mean_latency", "peak_gpu_memory"}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_protocol(path):
    cfg = yaml.safe_load(path.read_text(encoding="utf8"))
    entries = {k: v for group in cfg["metrics"].values() for k, v in group.items()}
    if set(entries) != METRICS or not all(v["enabled"] for v in entries.values()):
        raise ValueError("offline_v1 requires all seven metrics")
    expected = dict(batch_size=1, repeat_runs=3, warmup_runs=5, protocol="offline_v1",
                    accuracy_run_id="run_01", synchronize_cuda=True, normalization_version="zh_v1",
                    include_model_loading_time=False, include_audio_file_loading_time=False,
                    include_model_preprocessing_time=True, include_decoding_time=True,
                    include_postprocessing_time=True, include_vad_time=False, gpu_memory_backend="nvml",
                    failure_policy="full_deletion_and_incomplete_run")
    if cfg["schema_version"] != "2.0" or any(cfg["benchmark"].get(k) != v for k, v in expected.items()):
        raise ValueError("configuration conflicts with offline_v1")
    if entries["std_depth_cer"]["ddof"] != 0 or cfg["benchmark"]["gpu_memory_sample_interval_ms"] <= 0:
        raise ValueError("invalid depth dispersion or memory sampling configuration")
    return cfg


def environment(device):
    import torch
    dependencies = {}
    for pkg in ("torch", "torchaudio", "transformers", "funasr", "openai-whisper", "jiwer",
                "rapidfuzz", "opencc-python-reimplemented", "numpy", "pyyaml", "psutil", "nvidia-ml-py", "qwen-asr", "accelerate"):
        try:
            dependencies[pkg] = packages.version(pkg)
        except packages.PackageNotFoundError:
            dependencies[pkg] = None
    env = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
               cpu=platform.machine(), cpu_threads=torch.get_num_threads(), cuda_build=torch.version.cuda,
               packages=dependencies, device=device, gpu_uuid=None, gpu_name=None, driver=None,
               gpu_total_memory_mib=None)
    if device == "cuda:0":
        info = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total",
                                        "--format=csv,noheader,nounits"], text=True)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        lines = [line.split(", ") for line in info.strip().splitlines()]
        if visible and visible.startswith("GPU-"):
            lines = [line for line in lines if line[0] == visible]
        elif visible not in (None, "0") or len(lines) != 1:
            raise ValueError("select one physical GPU by full UUID in CUDA_VISIBLE_DEVICES")
        if len(lines) != 1 or not torch.cuda.is_available():
            raise RuntimeError("requested CUDA GPU unavailable")
        uuid, name, driver, mib = lines[0]
        env.update(gpu_uuid=uuid, gpu_name=name, driver=driver, gpu_total_memory_mib=int(mib))
    elif device != "cpu":
        raise ValueError("use cuda:0 on the selected GPU, or cpu for synthetic tests")
    return env


def warmup_inputs(paths, benchmark_rows, root):
    if len(paths) != 5:
        raise ValueError("provide five fixed dev WAVs for warmup")
    dev, seen_pcm = [], set()
    for file in paths:
        path = Path(file).resolve(strict=True)
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (16000, 1, 2, "NONE"):
                raise ValueError("invalid warmup format: {}".format(path))
            frames = wav.getnframes()
            pcm = wav.readframes(frames)
        identity = hashlib.sha256(pcm).hexdigest()
        if not frames or len(pcm) != frames * 2 or identity in seen_pcm:
            raise ValueError("empty, truncated or duplicate warmup WAV: {}".format(path))
        seen_pcm.add(identity)
        dev.append(dict(path=str(path), audio_sha256=file_hash(path), duration=frames / 16000))
    for row in benchmark_rows:
        with wave.open(str(root / row["audio_path"]), "rb") as wav:
            if hashlib.sha256(wav.readframes(wav.getnframes())).hexdigest() in seen_pcm:
                raise ValueError("warmup overlaps benchmark PCM: " + row["utterance_id"])
    return dev


def record(row, identity, status, hypothesis=None, elapsed=None, error=None):
    reference = normalize(row["reference"])
    prediction = normalize(hypothesis) if hypothesis is not None else ""
    saved = {k: row.get(k) for k in ("utterance_id", "audio_path", "audio_sha256", "source_id",
                                     "session_id", "depth", "speaker_id", "reference", "audio_duration")}
    return dict(saved, **identity, **score(reference, prediction), schema_version="2.0",
                text_type=row["sentence_type"], reference_norm=reference, hypothesis=hypothesis,
                hypothesis_norm=prediction, inference_time=elapsed, status=status, attempt=1,
                error_type=type(error).__name__ if error else None,
                error_message=str(error) if error else None, hypothesis_raw=hypothesis)


def run_worker(directory, rows, data_root, warmup, identity, config, env):
    import torch
    model = config["model"]
    options = config["evaluation"]["benchmark"]
    seed = options["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if env["gpu_uuid"]:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    runtime = {}
    monitor = GPUMonitor(directory / "gpu_memory.jsonl", env["gpu_uuid"], options["gpu_memory_sample_interval_ms"])
    module, cls = model["adapter"].split(":")
    adapter = getattr(importlib.import_module(module), cls)()
    outputs = directory / "utterance_results.jsonl"
    try:
        with torch.inference_mode(), outputs.open("x", encoding="utf8") as stream:
            runtime = adapter.load(dict(model))
            if not isinstance(runtime, dict) or not all(runtime.get(k) for k in ("backend", "precision")):
                raise ValueError("adapter.load must report actual backend and precision")
            with monitor:
                for item in warmup:
                    path = Path(item["path"])
                    wave_row = dict(audio_path=path.name, sample_rate=16000,
                                    audio_sha256=item["audio_sha256"], audio_duration=item["duration"], over_25s=item["duration"] > 25)
                    adapter.transcribe(load_audio(wave_row, path.parent), 16000)
                adapter.synchronize()
                for row in rows:
                    samples = load_audio(row, data_root)
                    try:
                        hyp, elapsed = timed_transcribe(adapter, samples, row["sample_rate"])
                        if not isinstance(hyp, str):
                            raise TypeError("adapter output must be text")
                    except Exception as exc:
                        status = ("oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else
                                  "timeout" if isinstance(exc, TimeoutError) else "error")
                        result = record(row, identity, status, error=exc)
                    else:
                        result = record(row, identity, "ok", hypothesis=hyp, elapsed=elapsed)
                        result["hypothesis_raw"] = getattr(adapter, "raw_text", hyp)
                    append_record(stream, result)
    finally:
        adapter.close()
    write_json(directory / "worker_state.json", dict(runtime=runtime, pid=os.getpid(),
               peak_gpu_memory=monitor.peak_mib, memory_measurement=monitor.measurement))


class _WorkerLock:
    """Transfer the locked directory fd with the worker's spawn-time file descriptors."""
    def __init__(self, fd):
        self.fd = fd

    def __reduce__(self):
        handle = DupFd(self.fd)
        return handle.detach, ()


def launch_worker(fd, *args):
    # Keep the directory lock alive if the parent exits while this worker writes.
    try:
        _logged_worker(*args)
    finally:
        os.close(fd)


def _logged_worker(*args):
    directory = args[0]
    with (directory / "worker.log").open("x", encoding="utf8") as log:
        try:
            print("worker PID", os.getpid(), file=log, flush=True)
            run_worker(*args)
        except BaseException:
            traceback.print_exc(file=log)
            raise


def finish_run(directory, rows, identity, cfg, manifest_hash, exitcode):
    path = directory / "utterance_results.jsonl"
    saved = records(path) if path.exists() else []
    ids = [r["utterance_id"] for r in rows]
    # The worker writes and flushes in manifest order; preserve partial records for diagnosis.
    if [r["utterance_id"] for r in saved] != ids[:len(saved)]:
        raise ValueError("unexpected, reordered or duplicate IDs in " + str(path))
    for row, item in zip(rows, saved):
        if (any(item[k] != v for k, v in identity.items()) or
                any(item[k] != row[k] for k in ("reference", "depth", "audio_duration", "audio_sha256"))):
            raise ValueError("row metadata differs from manifest or run identity")
    if exitcode:
        failure = RuntimeError("worker exited {} (see worker.log)".format(exitcode))
        with path.open("a", encoding="utf8") as stream:
            for row in rows[len(saved):]:
                item = record(row, identity, "not_run", error=failure)
                append_record(stream, item)
                saved.append(item)
        memory_path = directory / "gpu_memory.jsonl"
        if not memory_path.exists():
            memory_path.touch()
        state = dict(runtime={}, peak_gpu_memory=None, memory_measurement={
            "backend": "nvml_process_tree", "unit": "MiB", "target_interval_ms": cfg["gpu_memory_sample_interval_ms"],
            "observed_interval_ms": None, "num_samples": len(records(memory_path)), "sampling_log": memory_path.name})
    else:
        state = json.loads((directory / "worker_state.json").read_text())
    run = summarize_run(saved, ids, state["peak_gpu_memory"])
    if exitcode:
        run["status"] = "incomplete"
        run["statistics"]["total_inference_time"] = None
        for k in ("rtf", "mean_latency", "peak_gpu_memory"):
            run["metrics"][k] = None
    run.update(identity, protocol=cfg["protocol"], schema_version="2.0", manifest_sha256=manifest_hash,
               normalization_version=cfg["normalization_version"], memory_measurement=state["memory_measurement"],
               backend=state["runtime"].get("backend"), precision=state["runtime"].get("precision"),
               worker_pid=state.get("pid"), worker_exitcode=exitcode)
    write_json(directory / "run_summary.json", run)
    if run["status"] == "complete":
        (directory / "_SUCCESS").touch(exist_ok=False)
    return run


def run_experiment(model_id, registry, warmup_paths, output_root, *, manifest=FROZEN, data_root=DATA,
                   metrics_config=PROJECT / "config/metrics_config.yaml", synthetic=False, pilot=False,
                   config_version=None, resume=False):
    import re
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", model_id):
        raise ValueError("invalid model_id")
    evaluation = read_protocol(metrics_config)
    models = yaml.safe_load(registry.read_text(encoding="utf8"))
    model = dict(models.get("defaults", {}))
    model.update(models["models"][model_id])
    if not model["enabled"] or not model.get("adapter"):
        raise ValueError("adapter not enabled/registered for " + model_id)
    if synthetic and pilot:
        raise ValueError("conflicting protocols")
    if not synthetic:
        if (not pilot and manifest.resolve() != FROZEN.resolve()) or model["device"] != "cuda:0":
            raise ValueError("offline_v1 requires the frozen benchmark and CUDA")
        if not model.get("revision") or not Path(model.get("local_model_path") or "/nonexistent").exists():
            raise ValueError("a pinned local checkpoint is required")
    elif manifest.resolve() == FROZEN.resolve():
        raise ValueError("synthetic protocol requires a fixture manifest")
    options = evaluation["benchmark"]
    if synthetic:
        options["protocol"] = "mock_v1"
    if pilot:
        options["protocol"] = "pilot_v1"
        rows = load_pilot_manifest(manifest, data_root, FROZEN)
    else:
        rows = load_manifest(manifest, data_root)
    dev = warmup_inputs(warmup_paths, rows, data_root)
    env = environment(model["device"])
    config = dict(evaluation=evaluation, model=model, model_id=model_id, warmup=dev)
    config_hash, env_hash, manifest_hash = fingerprint(config), fingerprint(env), file_hash(manifest)
    sources = sorted((PROJECT / "benchmark").rglob("*.py")) + [PROJECT / "config/metrics.py"]
    code_hash = fingerprint({p.relative_to(PROJECT).as_posix(): file_hash(p) for p in sources})
    experiment = fingerprint([manifest_hash, config_hash, env_hash, code_hash])
    stage = "framework" if synthetic else "pilot" if pilot else "benchmark"
    precision = model.get("requested_precision")
    version = config_version if config_version is not None else (precision + "_v1" if precision else "v1")
    directory = result_directory(output_root, model_id, stage, version, manifest.stem)
    base = dict(experiment_id=experiment, model_id=model_id)
    with experiment_directory(directory, experiment, resume) as lock:
        for name, expected in (("environment.json", env), ("resolved_config.yaml", config)):
            path = directory / name
            if path.exists():
                if fingerprint(yaml.safe_load(path.read_text(encoding="utf8"))) != fingerprint(expected):
                    raise ValueError("stored configuration mismatch: " + str(path))
            elif any(directory.glob("run_*")) or (directory / "summary.json").exists():
                raise ValueError("missing experiment metadata: " + str(path))
            elif name == "environment.json":
                write_json(path, env)
            else:
                path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf8")
        final = directory / "summary.json"
        if final.exists():
            previous = json.loads(final.read_text())
            if previous["status"] == "complete":
                for number in range(1, options["repeat_runs"] + 1):
                    sub = directory / "run_{:02}".format(number)
                    read_complete_run(sub, base, manifest_hash, rows)
                return directory
            archive = directory / "attempts" / "summary_attempt_01.json"
            archive.parent.mkdir(exist_ok=True)
            if not archive.exists():
                # Keep the last published summary readable until a retry has finished.
                with archive.open("xb") as stream:
                    stream.write(final.read_bytes())
        return _run_repeats(directory, lock, base, config, env, rows, data_root, manifest,
                            manifest_hash, config_hash, env_hash, code_hash, synthetic, pilot)


def read_complete_run(sub, base, manifest_hash, rows):
    for name in ("_SUCCESS", "utterance_results.jsonl", "gpu_memory.jsonl", "worker_state.json", "worker.log"):
        if not (sub / name).is_file():
            raise ValueError("missing completed run artifact: " + str(sub / name))
    run = json.loads((sub / "run_summary.json").read_text())
    identity = dict(base, run_id=sub.name)
    saved = records(sub / "utterance_results.jsonl")
    if (run["status"] != "complete" or run["manifest_sha256"] != manifest_hash or
            any(run[k] != v for k, v in identity.items()) or
            [r["utterance_id"] for r in saved] != [r["utterance_id"] for r in rows] or
            any(r["status"] != "ok" or any(r[k] != v for k, v in identity.items()) for r in saved)):
        raise ValueError("completed run identity or coverage mismatch: " + str(sub))
    return run


def _run_repeats(directory, lock, base, config, env, rows, data_root, manifest,
                 manifest_hash, config_hash, env_hash, code_hash, synthetic, pilot):
    options = config["evaluation"]["benchmark"]
    model, dev = config["model"], config["warmup"]
    runs = []
    for number in range(1, options["repeat_runs"] + 1):
        identity = dict(base, run_id="run_{:02}".format(number))
        run_dir = directory / identity["run_id"]
        if (run_dir / "_SUCCESS").exists():
            runs.append(read_complete_run(run_dir, base, manifest_hash, rows))
            continue
        if run_dir.exists():
            archive = directory / "attempts" / (run_dir.name + "_attempt_01")
            archive.parent.mkdir(exist_ok=True)
            if archive.exists():
                raise FileExistsError("retry already used: " + str(archive))
            run_dir.rename(archive)
        run_dir.mkdir()
        worker = multiprocessing.get_context("spawn").Process(target=launch_worker, args=(
            _WorkerLock(lock), run_dir, rows, data_root, dev, identity, config, env))
        worker.start()
        worker.join()
        runs.append(finish_run(run_dir, rows, identity, options, manifest_hash, worker.exitcode))
    notes = []
    if pilot:
        notes.append("engineering pilot: depth keys 1/2/3 represent duration <5 s, 5–25 s, >25 s")
    if synthetic:
        notes.append("synthetic test fixture")
    if not model.get("comparability_verified"):
        notes.append("adapter protocol qualification pending")
    meta = dict(base, schema_version="2.0", model_name=model["model_name"], model_version=model.get("revision"),
                checkpoint_id=model["checkpoint_id"], model_revision=model.get("revision"), dataset_version=manifest.stem,
                manifest_sha256=manifest_hash, config_sha256=config_hash, code_commit=None, source_sha256=code_hash,
                environment_sha256=env_hash, normalization_version=options["normalization_version"],
                protocol=options["protocol"], device=model["device"], gpu_uuid=env["gpu_uuid"],
                gpu_total_memory_mib=env["gpu_total_memory_mib"], precision=runs[0]["precision"],
                backend=runs[0]["backend"], quantization=model.get("quantization"), batch_size=1,
                comparability_notes=notes)
    write_json(directory / "summary.json", model_summary(directory, meta, runs))
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-registry", type=Path, default=PROJECT / "config/model_registry.yaml")
    parser.add_argument("--warmup", nargs=5, type=Path, required=True, metavar="DEV_WAV")
    parser.add_argument("--output-root", type=Path, default=PROJECT / "results")
    parser.add_argument("--config-version", help="directory label (default: requested precision + _v1)")
    parser.add_argument("--resume", action="store_true", help="reuse matching runs and resume interrupted work")
    parser.add_argument("--pilot-manifest", type=Path, help="independent engineering fixtures; WAV paths relative to manifest directory")
    args = parser.parse_args()
    directory = run_experiment(args.model_id, args.model_registry, args.warmup, args.output_root,
                               manifest=args.pilot_manifest or FROZEN,
                               data_root=args.pilot_manifest.parent if args.pilot_manifest else DATA,
                               pilot=args.pilot_manifest is not None, config_version=args.config_version, resume=args.resume)
    print(directory)
    if json.loads((directory / "summary.json").read_text())["status"] != "complete":
        sys.exit(2)


if __name__ == "__main__":
    main()
