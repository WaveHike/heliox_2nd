from unittest.mock import Mock

import numpy as np
import pytest


@pytest.mark.parametrize("raw,clean", [(" 潜水 2.5 米 ", "潜水 2.5 米"), ("", ""), ("。", "。")])
def test_full_input_and_native_text(raw, clean):
    from benchmark.adapters.paraformer import ParaformerAdapter
    adapter = ParaformerAdapter()
    adapter.engine = Mock()
    adapter.engine.generate.return_value = [{"text": raw}]
    wave = np.ones(813288, dtype=np.float32)
    assert adapter.transcribe(wave, 16000) == clean and adapter.raw_text == raw
    adapter.engine.generate.assert_called_once_with(input=wave, fs=16000, batch_size=1, cache={})


@pytest.mark.parametrize("bad", [None, [], [{}], [{"text": 1}], [{"text": ""}, {"text": "二"}]])
def test_invalid_native_result(bad):
    from benchmark.adapters.paraformer import ParaformerAdapter
    adapter = ParaformerAdapter()
    adapter.engine = Mock()
    adapter.engine.generate.return_value = bad
    with pytest.raises((ValueError, TypeError)):
        adapter.transcribe(np.zeros(16000, dtype=np.float32), 16000)


def test_reject_bad_rate_and_non_mono_before_decode():
    from benchmark.adapters.paraformer import ParaformerAdapter
    adapter = ParaformerAdapter()
    adapter.engine = Mock()
    for wave, rate in [(np.zeros(320, np.float32), 8000), (np.zeros((2, 320), np.float32), 16000),
                       (np.zeros(320, np.int16), 16000), (np.zeros(0, np.float32), 16000)]:
        with pytest.raises(ValueError):
            adapter.transcribe(wave, rate)
    adapter.engine.generate.assert_not_called()


@pytest.mark.parametrize("model_id", ["paraformer_zh", "paraformer_aishell2"])
def test_adapter_rejects_wrong_protocol_and_corrupt_assets(tmp_path, model_id):
    import yaml
    from benchmark.adapters.paraformer import ParaformerAdapter
    from benchmark.runner import PROJECT
    cfg = yaml.safe_load((PROJECT / "config/model_registry.yaml").read_text())
    model = dict(cfg["defaults"])
    model.update(cfg["models"][model_id])
    adapter = ParaformerAdapter()
    for k in ("vad_enabled", "punc_enabled", "external_lm_enabled", "hotword_enabled", "use_itn"):
        with pytest.raises(ValueError, match="protocol"):
            adapter.load(dict(model, **{k: True}))
    local = tmp_path / model["revision"]
    local.mkdir()
    for name in model["asset_sha256"]:
        (local / name).write_bytes(b"fixture")
    with pytest.raises(ValueError, match="SHA-256"):
        adapter.load(dict(model, local_model_path=str(local)))


def test_archived_development_acceptance():
    import json
    import yaml
    from benchmark.dataset import load_pilot_manifest
    from benchmark.runner import FROZEN, PROJECT
    from scripts.summarize_results import verify_experiment
    cfg = yaml.safe_load((PROJECT / "config/model_registry.yaml").read_text())["models"]["paraformer_zh"]
    root = PROJECT / "results/paraformer_zh"
    pilot = root / "pilot" / cfg["config_version"]
    if not (pilot / "summary.json").exists():
        pytest.skip("archived Paraformer development run unavailable")
    dev = PROJECT / "development/sensevoice/sensevoice_dev.jsonl"
    rows = load_pilot_manifest(dev, dev.parent, FROZEN)
    summary, data, _ = verify_experiment(pilot, "paraformer_zh", dev, rows, protocol="pilot_v1")
    assert summary["precision"] == cfg["requested_precision"] and [len(r) for r in data] == [12]*3
    smoke = json.loads((root / "smoke" / summary["precision"] / "smoke.json").read_text())
    assert cfg["parameter_count"] == smoke["runtime"]["parameter_count"]
    for row in smoke["rows"]:
        call, = row["encoder_calls"]
        assert call["finite"]
        assert call["valid_frames"] == call["input_frames"] == call["output_frames"] == row["expected_lfr_frames"]
    assert max(r["audio_duration"] for r in smoke["rows"]) == max(r["audio_duration"] for r in rows)


def test_existing_whisper_precision_report(tmp_path, monkeypatch):
    from scripts import summarize_results as report
    source = report.PROJECT / "results/whisper_large_v3/benchmark" / report.FROZEN.stem / "fp16_v1"
    if not source.is_dir():
        pytest.skip("archived Whisper formal run unavailable")
    dest = tmp_path / source.relative_to(report.PROJECT / "results")
    dest.parent.mkdir(parents=True)
    dest.symlink_to(source, target_is_directory=True)
    monkeypatch.setattr(report, "figures", lambda folder, *args: folder.mkdir())
    out = report.generate(tmp_path, report.PROJECT / "config/model_registry.yaml", {"whisper_large_v3": "fp16_v1"})
    assert "FP16/FP32 mixed (FP32 weights)" in (out / "paper_main_table.md").read_text()


def test_aishell2_full_length_fp32_development_evidence():
    import json
    from benchmark.runner import PROJECT

    path = PROJECT / "results/paraformer_aishell2/smoke/fp32/smoke.json"
    if not path.exists():
        pytest.skip("AISHELL2 smoke evidence unavailable")
    smoke = json.loads(path.read_text())
    assert "error" not in smoke and smoke["runtime"]["parameter_dtype"] == "torch.float32"
    assert max(r["audio_duration"] for r in smoke["rows"]) == 50.8305
    for row in smoke["rows"]:
        call, = row["encoder_calls"]
        assert call["valid_frames"] == call["input_frames"] == row["expected_lfr_frames"]
        assert call["output_frames"] == ((call["input_frames"] - 1) // 2 - 1) // 2
        assert call["finite"]
        assert all(call[k] == "torch.float32" for k in ("input_dtype", "output_dtype", "decoder_input_dtype", "logits_dtype"))
