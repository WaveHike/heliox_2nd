from unittest.mock import Mock

import numpy as np
import pytest


def test_whisper_passes_entire_waveform_and_preserves_text():
    from benchmark.adapters.whisper import WhisperAdapter
    adapter = WhisperAdapter()
    adapter.engine = Mock()
    adapter.options = {"language": "zh", "temperature": 0.0, "fp16": True}
    wave = np.zeros(813288, dtype=np.float32)
    adapter.engine.transcribe.return_value = {"text": " 開水 ", "segments": []}
    assert adapter.transcribe(wave, 16000) == "開水"
    assert adapter.raw_text == " 開水 "
    adapter.engine.transcribe.assert_called_once_with(wave, **adapter.options)
    adapter.engine.transcribe.return_value = {"text": None}
    with pytest.raises(TypeError):
        adapter.transcribe(wave, 16000)


def test_explicit_version_and_dev_isolation(tmp_path):
    from scripts.summarize_results import select_directory
    (tmp_path / "model/pilot/v1").mkdir(parents=True)
    assert select_directory(tmp_path, "model", "batch", None) is None
    base = tmp_path / "model/benchmark/batch"
    for version in ("v1", "v2"):
        (base / version).mkdir(parents=True)
    with pytest.raises(ValueError, match="version"):
        select_directory(tmp_path, "model", "batch", None)
    assert select_directory(tmp_path, "model", "batch", "v2") == base / "v2"


def test_grouped_corpus_and_three_run_timing():
    from scripts.summarize_results import grouped
    observations = [[dict(depth=12, text_type="short", substitutions=err, deletions=0, insertions=0,
                          ref_chars=n, audio_duration=sec, inference_time=factor * t)
                     for n, err, sec, t in [(1, 1, 1, 1), (9, 0, 3, 1)]] for factor in (1, 2, 3)]
    for field in ("depth", "text_type"):
        group, = grouped("a", observations, field)
        assert group["cer"] == 10 and group["rtf"] == 1 and group["mean_latency"] == 2


def test_generate_historical_and_exclude_incomplete(tmp_path, monkeypatch):
    import csv
    import json
    from scripts import summarize_results as report
    formal = report.PROJECT / "results/sensevoice_small/benchmark" / report.FROZEN.stem / "fp32_v1"
    if not formal.is_dir():
        pytest.skip("historical SenseVoiceSmall result unavailable")
    target = tmp_path / formal.relative_to(report.PROJECT / "results")
    target.parent.mkdir(parents=True)
    target.symlink_to(formal, target_is_directory=True)
    (tmp_path / "whisper_large_v3/benchmark" / report.FROZEN.stem / "fp16_v1").mkdir(parents=True)
    monkeypatch.setattr(report, "figures", lambda folder, *args: folder.mkdir())
    out = report.generate(tmp_path, report.PROJECT / "config/model_registry.yaml", {})
    assert out == tmp_path / "_model_comparison" / report.FROZEN.stem
    sources = json.loads((out / "sources.json").read_text())
    assert sources["whisper_large_v3"]["status"] == "excluded"
    assert sources["sensevoice_small"]["status"] == "included"
    summary = json.loads((formal / "summary.json").read_text())
    with (out / "model_comparison.csv").open() as stream:
        table = {r["Model"]: r for r in csv.DictReader(stream)}
    assert all(float(table["SenseVoiceSmall"][label]) == summary["metrics"][key]
               for label, key in zip(report.HEADER[2:], report.KEYS))
    assert table["Whisper-large-v3"]["Precision"] == ""
    with (out / "depth_comparison.csv").open() as stream:
        assert {r["depth"]: float(r["cer"]) for r in csv.DictReader(stream)} == summary["depth_cer"]
    with (out / "sentence_type_comparison.csv").open() as stream:
        assert {r["sentence_type"]: int(r["num_utterances"]) for r in csv.DictReader(stream)} == {"long": 84, "short": 307}


def test_bad_whisper_audio_and_valid_empty_prediction():
    from benchmark.adapters.whisper import WhisperAdapter
    adapter = WhisperAdapter()
    adapter.engine = Mock()
    adapter.options = {}
    adapter.engine.transcribe.return_value = {"text": "", "segments": []}
    wave = np.zeros(1024, dtype=np.float32)
    assert adapter.transcribe(wave, 16000) == ""
    for waveform, rate in [(wave, 8000), (wave[:, None], 16000), (wave.astype(np.int16), 16000)]:
        with pytest.raises(ValueError):
            adapter.transcribe(waveform, rate)


@pytest.mark.parametrize("model_id", ["whisper_large_v3", "whisper_small", "whisper_large_v3_turbo", "whisper_medium", "whisper_base", "whisper_tiny"])
def test_whisper_rejects_unverified_weights_and_prompts(tmp_path, model_id):
    import yaml
    from benchmark.adapters.whisper import WhisperAdapter
    from benchmark.runner import PROJECT
    cfg = yaml.safe_load((PROJECT / "config/model_registry.yaml").read_text())
    model = dict(cfg["defaults"])
    model.update(cfg["models"][model_id])
    f = tmp_path / "large-v3.pt"
    f.write_bytes(b"untrusted fixture")
    model["local_model_path"] = str(f)
    with pytest.raises(ValueError, match="SHA-256"):
        WhisperAdapter().load(model)
    model["decoding"]["initial_prompt"] = "test"
    with pytest.raises(ValueError, match="prompts"):
        WhisperAdapter().load(model)


def test_worker_keeps_exception_timeout_and_oom(tmp_path, monkeypatch):
    import torch
    import yaml
    from benchmark import runner
    from tests.mock_experiment import MockAdapter, fixture

    registry, dev, manifest, root = fixture(tmp_path, "cpu")
    model = yaml.safe_load(registry.read_text())["models"]["mock"]
    rows = runner.records(manifest)
    warmup = runner.warmup_inputs(dev, rows, root)
    identity = dict(model_id="mock", experiment_id="diagnostic", run_id="run_01")
    evaluation = runner.read_protocol(runner.PROJECT / "config/metrics_config.yaml")
    errors = {1: RuntimeError("fixture"), 2: TimeoutError("fixture"), 3: torch.cuda.OutOfMemoryError("fixture")}

    def inject(self, waveform, sample_rate):
        key = round(float(waveform[0]) * 32768)
        if key in errors:
            raise errors[key]
        return "预热"

    monkeypatch.setattr(MockAdapter, "transcribe", inject)
    runner.run_worker(tmp_path, rows, root, warmup, identity, dict(model=model, evaluation=evaluation),
                      {"gpu_uuid": None})
    observed = runner.records(tmp_path / "utterance_results.jsonl")
    assert [r["status"] for r in observed] == ["error", "timeout", "oom"]
    assert all(r["deletions"] == r["ref_chars"] and r["inference_time"] is None for r in observed)


def test_reject_summary_with_wrong_precision(tmp_path):
    import json
    from scripts import summarize_results as report
    formal = report.PROJECT / "results/sensevoice_small/benchmark" / report.FROZEN.stem / "fp32_v1"
    if not formal.is_dir():
        pytest.skip("historical SenseVoiceSmall result unavailable")
    for file in formal.iterdir():
        if file.name != "summary.json":
            (tmp_path / file.name).symlink_to(file, target_is_directory=file.is_dir())
    summary = json.loads((formal / "summary.json").read_text())
    summary["precision"] = "fp16"
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="runtime mismatch"):
        report.verify_experiment(tmp_path, "sensevoice_small", report.FROZEN, report.records(report.FROZEN))


def test_multi_model_plots(tmp_path):
    from scripts import summarize_results as report
    values = dict.fromkeys(report.KEYS, 1.0)
    summaries = {k: {"metrics": values} for k in ("a", "b")}
    depth = [dict(model_id=k, depth=d, cer=d) for k in summaries for d in (12, 25)]
    types = [dict(model_id=k, sentence_type=t, cer=20) for k in summaries for t in ("short", "long")]
    out = tmp_path / "figures"
    report.figures(out, {"a": "First", "b": "Second"}, summaries, depth, types)
    assert {p.stem for p in out.glob("*.png") if p.stat().st_size > 0} == set(report.FIGURES)


def check_whisper_pilot_precision_and_long_input(model_id):
    import json
    import yaml
    from benchmark.dataset import load_pilot_manifest
    from scripts import summarize_results as report
    root = report.PROJECT / "results"
    pilot = report.result_directory(root, model_id, "pilot", "fp16_v1")
    if not (pilot / "summary.json").is_file():
        pytest.skip("accepted Whisper pilot unavailable")
    dev = report.PROJECT / "development/sensevoice/sensevoice_dev.jsonl"
    rows = load_pilot_manifest(dev, dev.parent, report.FROZEN)
    summary, observations, _ = report.verify_experiment(pilot, model_id, dev, rows, "pilot_v1")
    assert summary["precision"] == "fp16" and len(observations) == 3
    smoke = json.loads((root / model_id / "smoke/fp16/smoke.json").read_text())
    longest = max(rows, key=lambda row: row["audio_duration"])
    measured, = (item for item in smoke["rows"] if item["file"] == longest["audio_path"])
    assert measured["audio_duration"] == longest["audio_duration"] > 30
    assert len(measured["encoder_windows"]) >= 2 and max(measured["segment_ends"]) > 30
    assert all(w["input_dtype"] == w["output_dtype"] == "torch.float16" for w in measured["encoder_windows"])
    cfg = yaml.safe_load((report.PROJECT / "config/model_registry.yaml").read_text())["models"][model_id]
    assert cfg["decoding"].items() <= smoke["runtime"]["decoding"].items()
    assert cfg["parameter_count"] == smoke["runtime"]["parameter_count"]
    assert cfg["checkpoint_sha256"] == cfg["revision"] == smoke["runtime"]["revision"]
    return cfg


def test_accepted_whisper_pilot_precision_and_long_input():
    cfg = check_whisper_pilot_precision_and_long_input("whisper_large_v3")
    assert cfg["enabled"]


@pytest.mark.parametrize("model_id", ["whisper_medium", "whisper_base", "whisper_tiny"])
def test_additional_whisper_pilots_preserve_historical_decoding(model_id):
    import yaml
    from benchmark.runner import PROJECT

    cfg = check_whisper_pilot_precision_and_long_input(model_id)
    historical = yaml.safe_load((PROJECT / "config/model_registry.yaml").read_text())["models"]["whisper_large_v3"]
    assert cfg["decoding"] == historical["decoding"]
    assert cfg["n_mels"] == 80
