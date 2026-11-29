import json
from pathlib import Path

import pytest

from benchmark.result_io import model_summary, records, write_json
from benchmark.runner import finish_run, record, warmup_inputs
from tests.mock_experiment import fixture, run_fixture


@pytest.mark.parametrize("failure", [False, True])
def test_cpu_end_to_end(tmp_path, failure):
    directory = run_fixture(tmp_path, "cpu", failure)
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["metrics"]["overall_cer"] == 60
    assert summary["status"] == ("incomplete" if failure else "memory_unavailable")
    assert not summary["comparable"]
    assert summary["metrics"]["peak_gpu_memory"] is None
    assert summary["metrics"]["rtf"] is None  # strict model-level aggregate
    assert (directory / "environment.json").exists()
    pids = set()
    for sub in directory.glob("run_*"):
        run = json.loads((sub / "run_summary.json").read_text())
        pids.add(run["worker_pid"])
        assert run["worker_exitcode"] == 0
        rows = records(sub / "utterance_results.jsonl")
        assert [r["reference_norm"] for r in rows] == ["气", "下潜", "潜水"]
        assert rows[0]["hypothesis_norm"] == "气"
        assert rows[1]["status"] == ("timeout" if failure else "ok")
        assert rows[1]["hypothesis"] == (None if failure else "")
        assert rows[1]["deletions"] == 2 and rows[2]["insertions"] == 1
        assert (sub / "gpu_memory.jsonl").exists()
        assert not (sub / "_SUCCESS").exists()
        if failure:
            assert run["metrics"]["rtf"] is None and rows[1]["inference_time"] is None
        else:
            total = sum(r["inference_time"] for r in rows)
            assert run["metrics"]["rtf"] == pytest.approx(total / .6)
            assert run["metrics"]["mean_latency"] == pytest.approx(total / 3)
    assert len(pids) == 3


def test_complete_repeat_aggregation(tmp_path):
    runs = []
    for i, hyp in enumerate(["甲", "乙", "甲"], 1):
        rid = "run_{:02}".format(i)
        sub = tmp_path / rid
        sub.mkdir()
        (sub / "utterance_results.jsonl").write_text(json.dumps(dict(utterance_id="a", hypothesis_norm=hyp)) + "\n")
        runs.append(dict(run_id=rid, status="complete", depth_cer={}, depth_statistics=[],
                         statistics=dict(num_depths=2, num_failed_utterances=0),
                         metrics=dict(overall_cer=i, macro_depth_cer=i, worst_depth_cer=i, std_depth_cer=i,
                                      rtf=i, mean_latency=5*i, peak_gpu_memory=10*i)))
    s = model_summary(tmp_path, {"comparability_notes": []}, runs)
    assert [s["metrics"][k] for k in ("overall_cer", "macro_depth_cer", "worst_depth_cer", "std_depth_cer")] == [1]*4
    assert s["metrics"]["rtf"] == 2 and s["metrics"]["mean_latency"] == 10
    assert s["metrics"]["peak_gpu_memory"] == 30
    assert s["repeat_statistics"]["prediction_mismatch_count"] == 1


def test_warmup_overlap_and_invalid_json(tmp_path):
    _, dev, manifest, root = fixture(tmp_path, "cpu")
    rows = records(manifest)
    with pytest.raises(ValueError, match="overlaps"):
        warmup_inputs(dev[:4] + [root / rows[0]["audio_path"]], rows, root)
    path = tmp_path / "invalid.json"
    with pytest.raises(ValueError):
        write_json(path, {"x": float("nan")})
    assert not path.exists()


def test_worker_exit_after_last_prediction_invalidates_run_time(tmp_path):
    _, _, manifest, _ = fixture(tmp_path, "cpu")
    rows = records(manifest)
    identity = dict(experiment_id="fixture", model_id="mock", run_id="run_01")
    path = tmp_path / "utterance_results.jsonl"
    with path.open("w", encoding="utf8") as stream:
        for row in rows:
            item = record(row, identity, "ok", hypothesis=row["reference"], elapsed=0.01)
            stream.write(json.dumps(item) + "\n")
    options = dict(gpu_memory_sample_interval_ms=20, protocol="mock_v1", normalization_version="zh_v1")
    run = finish_run(tmp_path, rows, identity, options, "fixture", exitcode=1)
    assert run["status"] == "incomplete" and not (tmp_path / "_SUCCESS").exists()
    assert run["statistics"]["total_inference_time"] is None
    assert all(run["metrics"][key] is None for key in ("rtf", "mean_latency", "peak_gpu_memory"))
    assert run["metrics"]["overall_cer"] == 0 and len(records(path)) == len(rows)
