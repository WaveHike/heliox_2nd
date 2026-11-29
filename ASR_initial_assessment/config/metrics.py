"""Seven benchmark metrics, per run. CER is percent and memory is MiB."""
from collections import Counter
from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real

import numpy as np


_EDIT_FIELDS = ("substitutions", "deletions", "insertions")
_FAILURES = ("error", "timeout", "oom", "not_run")


def _number(value, field, positive=False):
    if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError("invalid numeric value for {}: {!r}".format(field, value))
    return value


def _validate_observation(row):
    for field in (*_EDIT_FIELDS, "ref_chars"):
        value = row.get(field)
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
            raise ValueError("{} must be a nonnegative integer".format(field))
    ref_chars = row["ref_chars"]
    if ref_chars == 0 or row["substitutions"] + row["deletions"] > ref_chars:
        raise ValueError("invalid ref_chars or more substituted/deleted characters than reference")
    if "reference_norm" in row:
        ref = row["reference_norm"]
        if not isinstance(ref, str) or len(ref) != ref_chars:
            raise ValueError("reference_norm length differs from ref_chars")

    _number(row.get("audio_duration"), "audio_duration", positive=True)
    if "inference_time" not in row:
        raise ValueError("missing inference_time")
    status = row.get("status", "ok")  # Legacy numeric fixtures omit the status.
    if status == "ok":
        _number(row["inference_time"], "inference_time")
        if "hypothesis" in row and not isinstance(row["hypothesis"], str):
            raise ValueError("successful hypothesis must be a string")
        if "hypothesis_norm" in row:
            hyp = row["hypothesis_norm"]
            if not isinstance(hyp, str) or len(hyp) != ref_chars - row["deletions"] + row["insertions"]:
                raise ValueError("hypothesis_norm length inconsistent with edit counts")
    elif status in _FAILURES:
        if (row["inference_time"] is not None or row["deletions"] != ref_chars
                or row["substitutions"] or row["insertions"] or row.get("hypothesis") is not None
                or row.get("hypothesis_norm", "") != ""):
            raise ValueError("failed row requires full deletion, null hypothesis/time and empty normalized hypothesis")
    else:
        raise ValueError("unknown utterance status: {!r}".format(status))
    depth = _number(row.get("depth"), "depth")
    # Numeric ordering and one JSON key for equivalent depths such as 118 and 118.0.
    return int(depth) if int(depth) == depth else float(depth)


def _aggregate(rows, peak_gpu_memory):
    if not rows:
        raise ValueError("Empty evaluation results")
    if peak_gpu_memory is not None:
        peak_gpu_memory = float(_number(peak_gpu_memory, "peak_gpu_memory"))
    groups = {}
    total_inference_time = 0.0
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("each result must be a mapping")
        depth = _validate_observation(row)
        if depth not in groups:
            groups[depth] = dict(depth=depth, num_utterances=0, num_failed_utterances=0,
                                 audio_duration=0.0, ref_chars=0, substitutions=0,
                                 deletions=0, insertions=0)
        group = groups[depth]
        group["num_utterances"] += 1
        group["audio_duration"] += float(row["audio_duration"])
        for field in (*_EDIT_FIELDS, "ref_chars"):
            group[field] += int(row[field])
        if row.get("status", "ok") in _FAILURES:
            group["num_failed_utterances"] += 1
        else:
            total_inference_time += float(row["inference_time"])

    # Compute CER separately for each numeric depth from pooled edit counts.
    depth_statistics = [groups[depth] for depth in sorted(groups)]
    totals = Counter()
    for group in depth_statistics:
        totals.update({key: group[key] for key in (
            *_EDIT_FIELDS, "ref_chars", "audio_duration", "num_failed_utterances")})
        errors = sum(group[field] for field in _EDIT_FIELDS)
        group["cer"] = errors / group["ref_chars"] * 100
    failed = totals["num_failed_utterances"]
    total_audio_duration = totals["audio_duration"]
    _number(total_audio_duration, "total_audio_duration", positive=True)
    _number(total_inference_time, "total_inference_time")
    cer_values = np.array([group["cer"] for group in depth_statistics])
    worst_cer = float(np.max(cer_values))
    total_errors = sum(totals[field] for field in _EDIT_FIELDS)
    metrics = {
        "overall_cer": total_errors / totals["ref_chars"] * 100,
        "macro_depth_cer": float(np.mean(cer_values)),
        "worst_depth_cer": worst_cer,
        "std_depth_cer": float(np.std(cer_values, ddof=0)),
        "rtf": None if failed else total_inference_time / total_audio_duration,
        "mean_latency": None if failed else total_inference_time / len(rows),
        "peak_gpu_memory": None if failed else peak_gpu_memory,
    }
    for key, value in metrics.items():
        if value is not None:
            _number(value, key)
    statistics = {
        "num_expected_utterances": len(rows), "num_utterances": len(rows),
        "num_failed_utterances": failed, "num_depths": len(groups),
        "total_ref_chars": totals["ref_chars"],
        "total_substitutions": totals["substitutions"], "total_deletions": totals["deletions"],
        "total_insertions": totals["insertions"], "total_audio_duration": total_audio_duration,
        "total_inference_time": None if failed else total_inference_time,
        "worst_depths": [g["depth"] for g in depth_statistics if g["cer"] == worst_cer],
    }
    if failed:
        status = "not_run" if all(row.get("status") == "not_run" for row in rows) else "incomplete"
    else:
        status = "complete" if peak_gpu_memory is not None else "memory_unavailable"
    return {
        "metrics": metrics, "depth_cer": {str(g["depth"]): g["cer"] for g in depth_statistics},
        "depth_statistics": depth_statistics, "statistics": statistics, "status": status,
    }


def _id_set(ids, label):
    if isinstance(ids, (str, bytes)) or ids is None:
        raise ValueError("{} IDs must be a collection of identifiers".format(label))
    result = set()
    for uid in ids:
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError("invalid {} utterance_id: {!r}".format(label, uid))
        if uid in result:
            raise ValueError("duplicate {} utterance_id: {!r}".format(label, uid))
        result.add(uid)
    return result


def summarize_run(rows, expected_ids, peak_gpu_memory):
    """Require exactly one result per frozen ID, including explicit failure rows."""
    rows = list(rows)
    expected = _id_set(expected_ids, "expected")
    if not rows or not expected:
        raise ValueError("Empty results or expected IDs")
    for row in rows:
        if not isinstance(row, Mapping) or "status" not in row:
            raise ValueError("result row must include its status")
    actual = _id_set((row.get("utterance_id") for row in rows), "observed")
    if actual != expected:
        raise ValueError("utterance ID mismatch: missing={!r}, extra={!r}".format(
            sorted(expected - actual), sorted(actual - expected)))
    for field in ("experiment_id", "model_id", "run_id"):
        if any(field in row for row in rows):
            value = rows[0].get(field)
            if (not isinstance(value, str) or not value.strip()
                    or any(row.get(field) != value for row in rows)):
                raise ValueError("inconsistent {}".format(field))
    return _aggregate(rows, peak_gpu_memory)


def calculate_metrics(results, peak_gpu_memory):
    """Preserve the original flat numeric interface and numeric depth keys."""
    summary = _aggregate(list(results), peak_gpu_memory)
    statistics = summary["statistics"]
    return {
        **summary["metrics"],
        "depth_cer": {g["depth"]: g["cer"] for g in summary["depth_statistics"]},
        **{key: statistics[key] for key in ("num_utterances", "num_depths", "total_ref_chars",
                                            "total_audio_duration", "total_inference_time")},
    }
