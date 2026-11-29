"""Hand-scored examples for the zh_v1 and run aggregation contracts."""
import pytest

from config import metrics


def fixture_rows():
    return [
        dict(utterance_id=uid, status="ok", depth=depth, substitutions=sub,
             deletions=deleted, insertions=0, ref_chars=chars, audio_duration=dur,
             inference_time=elapsed)
        for uid, depth, sub, deleted, chars, dur, elapsed in [
            ("a", 0, 1, 0, 10, 2.0, 0.5),
            ("b", 0, 0, 0, 90, 8.0, 1.0),
            ("c", 300, 3, 1, 20, 4.0, 0.6),
        ]
    ]


def test_normalize_symmetric_unicode_and_numeric_semantics():
    from benchmark.normalization import normalize

    assert normalize(" 測 試：ＡＢＣ，負壓－３．５！") == normalize("测试abc负压−3.5")
    assert normalize(" 測 試：ＡＢＣ，負壓－３．５！") == "测试abc负压-3.5"
    assert normalize("3.5") != normalize("35")
    assert normalize("−.5") == "-.5"
    assert normalize("负压 － ３．５") == "负压-3.5"
    assert normalize("三百") != normalize("300")
    assert normalize("不不，嗯！") == "不不嗯"
    assert normalize("， \n") == ""
    with pytest.raises(TypeError):
        normalize(None)


@pytest.mark.parametrize("ref,hyp,counts", [
    ("甲乙", "甲乙", (0, 0, 0, 2)),
    ("甲乙", "甲丁", (1, 0, 0, 2)),
    ("甲乙", "乙", (0, 1, 0, 2)),
    ("甲乙", "甲丙乙", (0, 0, 1, 2)),
    ("甲乙", "", (0, 2, 0, 2)),
    ("甲乙", "乙甲", (2, 0, 0, 2)),  # diagonal first among equal-cost paths
    ("甲", "甲乙丙丁", (0, 0, 3, 1)),
])
def test_character_alignment(ref, hyp, counts):
    from benchmark.scoring import score

    assert score(ref, hyp) == dict(zip(
        ("substitutions", "deletions", "insertions", "ref_chars"), counts))


def test_score_rejects_empty_reference():
    from benchmark.scoring import score

    with pytest.raises(ValueError, match="reference"):
        score("", "甲")


def test_plan_fixture_and_legacy_interface():
    rows = fixture_rows()
    old_rows = [{k: v for k, v in row.items() if k not in ("status", "utterance_id")}
                for row in rows]
    legacy = metrics.calculate_metrics(old_rows, 1024)
    result = metrics.summarize_run(rows, ["c", "a", "b"], 1024)
    assert result["status"] == "complete"
    assert result["metrics"] == pytest.approx({
        "overall_cer": 100 * 5 / 120, "macro_depth_cer": 10.5, "worst_depth_cer": 20,
        "std_depth_cer": 9.5, "rtf": .15, "mean_latency": .7, "peak_gpu_memory": 1024,
    })
    assert {k: legacy[k] for k in result["metrics"]} == result["metrics"]
    assert legacy["depth_cer"] == {0: 1, 300: 20}
    assert legacy["total_inference_time"] == pytest.approx(2.1)
    assert result["depth_cer"] == {"0": 1, "300": 20}
    assert result["depth_statistics"][0] == {
        "depth": 0, "num_utterances": 2, "num_failed_utterances": 0,
        "audio_duration": 10, "ref_chars": 100, "substitutions": 1,
        "deletions": 0, "insertions": 0, "cer": 1,
    }
    assert result["statistics"] == {
        "num_expected_utterances": 3, "num_utterances": 3, "num_failed_utterances": 0,
        "num_depths": 2, "total_ref_chars": 120, "total_substitutions": 4,
        "total_deletions": 1, "total_insertions": 0, "total_audio_duration": 14,
        "total_inference_time": pytest.approx(2.1), "worst_depths": [300],
    }


@pytest.mark.parametrize("status", ["error", "oom", "timeout", "not_run"])
def test_failed_rows_count_as_deletions_and_invalidate_performance(status):
    rows = fixture_rows()
    rows[0].update(status=status, inference_time=None, substitutions=0, deletions=10,
                   hypothesis=None, hypothesis_norm="")
    result = metrics.summarize_run(rows, ["a", "b", "c"], 128)
    assert result["status"] == "incomplete"
    assert result["metrics"]["overall_cer"] == pytest.approx(14 / 120 * 100)
    assert result["statistics"]["num_failed_utterances"] == 1
    assert result["statistics"]["total_inference_time"] is None
    for key in ("rtf", "mean_latency", "peak_gpu_memory"):
        assert result["metrics"][key] is None
    assert result["depth_statistics"][0]["num_failed_utterances"] == 1


def test_missing_memory_preserves_valid_timings_with_tied_worst_depths():
    rows = fixture_rows()
    for row in rows:
        row.update(substitutions=0, deletions=0)
    result = metrics.summarize_run(rows, ["a", "b", "c"], None)
    assert result["status"] == "memory_unavailable"
    assert result["metrics"]["peak_gpu_memory"] is None
    assert result["metrics"]["rtf"] == pytest.approx(.15)
    assert result["statistics"]["worst_depths"] == [0, 300]


def test_ok_empty_hypothesis_one_depth_and_unbounded_insertions():
    row = fixture_rows()[0]
    row.update(hypothesis="", hypothesis_norm="", substitutions=0, deletions=10)
    result = metrics.summarize_run([row], ["a"], 50)
    assert result["status"] == "complete"
    assert result["metrics"]["overall_cer"] == 100
    assert result["metrics"]["std_depth_cer"] == 0
    assert result["statistics"]["num_depths"] == 1
    row.update(hypothesis="a" * 22, hypothesis_norm="a" * 22, deletions=0, insertions=12)
    assert metrics.summarize_run([row], ["a"], 50)["metrics"]["overall_cer"] == 120


@pytest.mark.parametrize("ids", [[], ["a", "a", "b", "c"], ["a", "b"], ["a", "b", "z"],
                                  ["a", "b", "c", "d"], [None, "b", "c"], "abc"])
def test_invalid_expected_ids_or_coverage(ids):
    with pytest.raises(ValueError):
        metrics.summarize_run(fixture_rows(), ids, 50)


def test_duplicate_actual_id_and_mixed_runs_rejected():
    rows = fixture_rows()
    rows[-1]["utterance_id"] = "b"
    with pytest.raises(ValueError, match="duplicate"):
        metrics.summarize_run(rows, ["a", "b", "c"], 50)
    rows = fixture_rows()
    rows[0]["run_id"] = "run_02"
    rows[1]["run_id"] = rows[2]["run_id"] = "run_01"
    with pytest.raises(ValueError, match="run_id"):
        metrics.summarize_run(rows, ["a", "b", "c"], 50)


@pytest.mark.parametrize("patch", [
    {"ref_chars": 0}, {"deletions": 12}, {"insertions": -1}, {"substitutions": True},
    {"depth": None}, {"depth": "300m"}, {"depth": float("nan")}, {"audio_duration": 0},
    {"audio_duration": float("inf")}, {"inference_time": None}, {"inference_time": -1},
    {"status": "stopped"}, {"reference_norm": ""}, {"hypothesis_norm": None},
    {"status": "error", "inference_time": None},
    {"status": "error", "substitutions": 0, "deletions": 10},
])
def test_invalid_metric_observations(patch):
    rows = fixture_rows()
    rows[0].update(patch)
    with pytest.raises(ValueError):
        metrics.summarize_run(rows, ["a", "b", "c"], 50)


@pytest.mark.parametrize("peak", [-1, float("nan"), float("inf"), True])
def test_invalid_observed_peak(peak):
    with pytest.raises(ValueError):
        metrics.summarize_run(fixture_rows(), ["a", "b", "c"], peak)


def test_empty_legacy_input_rejected():
    with pytest.raises(ValueError, match="[Ee]mpty"):
        metrics.calculate_metrics([], 1024)
