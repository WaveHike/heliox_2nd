import json

import pytest

from benchmark import result_io, runner
from tests.mock_experiment import fixture


def test_stage_model_dataset_and_version_isolation(tmp_path):
    for model in ("first", "second"):
        for version in ("fp32_v1", "fp32_v2"):
            for name in ("batch1", "batch2"):
                assert result_io.result_directory(tmp_path, model, "benchmark", version, name) == (
                    tmp_path / model / "benchmark" / name / version)
            assert result_io.result_directory(tmp_path, model, "pilot", version) == tmp_path / model / "pilot" / version
        assert result_io.result_directory(tmp_path, model, "smoke", "fp16") == tmp_path / model / "smoke/fp16"
    assert result_io.result_directory(tmp_path, "mock", "framework", "v1") == tmp_path / "_framework_tests/mock/v1"
    assert not list(tmp_path.iterdir())
    for unsafe in ("/escape", "..", "../v2", "a/b", ""):
        with pytest.raises(ValueError):
            result_io.result_directory(tmp_path, "mock", "pilot", unsafe)


def test_resume_interrupted_mock_and_reject_collision(tmp_path, monkeypatch):
    registry, dev, manifest, data = fixture(tmp_path, "cpu")
    def launch(resume=False):
        return runner.run_experiment("mock", registry, dev, tmp_path / "results", manifest=manifest,
                                     data_root=data, synthetic=True, config_version="v1", resume=resume)

    # Simulate parent interruption after the first worker has finalized a complete run.
    original = runner.finish_run
    def with_mock_memory(sub, *args):
        state_file = sub / "worker_state.json"
        state = json.loads(state_file.read_text())
        state["peak_gpu_memory"] = 1
        result_io.write_json(state_file, state)
        return original(sub, *args)

    def interrupt(sub, *args):
        run = with_mock_memory(sub, *args)
        if sub.name == "run_01":
            raise KeyboardInterrupt()
        return run

    monkeypatch.setattr(runner, "finish_run", interrupt)
    with pytest.raises(KeyboardInterrupt):
        launch()
    path = tmp_path / "results/_framework_tests/mock/v1"
    first = (path / "run_01/run_summary.json").read_bytes()
    with pytest.raises(FileExistsError):
        launch()
    monkeypatch.setattr(runner, "finish_run", with_mock_memory)
    partial = path / "run_02"
    partial.mkdir()
    (partial / "worker.log").write_text("interrupted")
    assert launch(True) == path
    assert (path / "attempts/run_02_attempt_01/worker.log").read_text() == "interrupted"
    assert (path / "run_01/run_summary.json").read_bytes() == first
    assert (path / "run_03/run_summary.json").is_file()
    snapshot = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}
    assert launch(True) == path
    assert all(p.read_bytes() == data for p, data in snapshot.items())
    registry.write_text(registry.read_text().replace("simulate_failure: false", "simulate_failure: true"))
    with pytest.raises(ValueError, match="experiment_id"):
        launch(True)
    assert all(p.read_bytes() == data for p, data in snapshot.items())

def test_smoke_lock_and_existing_result(tmp_path):
    path = result_io.result_directory(tmp_path, "example", "smoke", "fp32")
    with result_io.experiment_directory(path, "same"):
        with pytest.raises(BlockingIOError), result_io.experiment_directory(path, "same", resume=True):
            pytest.fail("concurrent writer acquired the directory")
    with pytest.raises(FileExistsError), result_io.experiment_directory(path, "same"):
        pytest.fail("overwrote smoke")
    with pytest.raises(ValueError, match="experiment_id"), result_io.experiment_directory(path, "different"):
        pytest.fail("overwrote smoke with different configuration")


def test_migrated_sensevoice_summary():
    path = result_io.result_directory(runner.PROJECT / "results", "sensevoice_small", "benchmark",
                                      "fp32_v1", runner.FROZEN.stem)
    if not path.exists():
        pytest.skip("archived SenseVoiceSmall results unavailable")
    summary = json.loads((path / "summary.json").read_text())
    hashes = [summary[k] for k in ("manifest_sha256", "config_sha256", "environment_sha256", "source_sha256")]
    assert result_io.fingerprint(hashes) == summary["experiment_id"]
    assert hashes[0] == runner.file_hash(runner.FROZEN)
    rows = result_io.records(runner.FROZEN)
    assert len(rows) == len({r["utterance_id"] for r in rows}) == 391
    base = {k: summary[k] for k in ("model_id", "experiment_id")}
    runs = [runner.read_complete_run(path / rid, base, hashes[0], rows) for rid in ("run_01", "run_02", "run_03")]
    rebuilt = result_io.model_summary(path, summary, runs)
    assert rebuilt == summary
