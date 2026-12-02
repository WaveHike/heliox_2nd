"""Strict UTF-8 result files and repeat aggregation (Plan §7)."""
import fcntl
import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from fractions import Fraction
from math import sqrt


def pstdev(values):
    """Preserve Python 3.8 population-std rounding across worker environments."""
    center = mean(values)
    total = sum((Fraction((x-center)**2) for x in values), Fraction())
    residual = sum((Fraction(x-center) for x in values), Fraction())
    return sqrt(float((total-residual**2/len(values))/len(values)))
from tempfile import NamedTemporaryFile


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf-8")


def fingerprint(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def result_directory(root, model_id, stage, version, benchmark_name=None):
    """Resolve a result path without creating directories."""
    parts = [model_id, version] + ([benchmark_name] if stage == "benchmark" else [])
    if any(not isinstance(p, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", p)
           for p in parts):
        raise ValueError("invalid result path component")
    if stage == "framework":
        return root / "_framework_tests" / model_id / version
    if stage == "benchmark":
        return root / model_id / stage / benchmark_name / version
    if stage in ("smoke", "pilot"):
        return root / model_id / stage / version
    raise ValueError("unknown result stage")


@contextmanager
def experiment_directory(directory, experiment_id, resume=False):
    """Serialize owners, including a worker still alive after its coordinator exits."""
    try:
        directory.mkdir(parents=True)
        created = True
    except FileExistsError:
        created = False
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = directory / "experiment.json"
        if created:
            write_json(marker, {"experiment_id": experiment_id})
        else:
            identities = [json.loads(p.read_text()).get("experiment_id")
                          for p in (marker, directory / "summary.json", directory / "smoke.json")
                          if p.is_file()]
            if not identities or any(value != experiment_id for value in identities):
                raise ValueError("experiment_id differs or is unavailable at {}. Use a new version.".format(directory))
            if not resume:
                raise FileExistsError("experiment already exists: {}".format(directory))
        yield fd
    finally:
        os.close(fd)


def write_json(path, value):
    data = json_bytes(value) + b"\n"
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink()
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def append_record(stream, row):
    stream.write(json_bytes(row).decode("utf-8") + "\n")
    stream.flush()


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def model_summary(directory, metadata, runs):
    if [r["run_id"] for r in runs] != ["run_01", "run_02", "run_03"]:
        raise ValueError("expected run_01, run_02, run_03 in order")
    first = runs[0]
    summary = dict(metadata, depth_cer=first["depth_cer"], depth_statistics=first["depth_statistics"],
                   metrics=dict(first["metrics"]), statistics=dict(first["statistics"], accuracy_run_id="run_01"))
    complete = all(r["status"] == "complete" for r in runs)
    statuses = {r["status"] for r in runs}
    summary["status"] = ("complete" if complete else "memory_unavailable"
                         if statuses <= {"complete", "memory_unavailable"} else "incomplete")
    notes = summary["comparability_notes"].copy()
    if any(r.get("memory_measurement", {}).get("other_compute_pids") for r in runs):
        if "other compute processes observed on the target GPU" not in notes:
            notes.append("other compute processes observed on the target GPU")
    if not complete:
        notes.append("planned runs lack complete performance or memory data")
    if first["statistics"]["num_depths"] < 2:
        notes.append("fewer than two depth groups")
    if len({(r.get("backend"), r.get("precision")) for r in runs}) > 1:
        notes.append("actual backend or precision differed across workers")
    summary.update(comparability_notes=notes, comparable=not notes)
    repeat = {"expected_runs": 3, "completed_runs": sum(r["status"] == "complete" for r in runs),
              "run_ids": [r["run_id"] for r in runs], "std_ddof": 0}
    for key in ("rtf", "mean_latency", "peak_gpu_memory"):
        values = [r["metrics"][key] for r in runs]
        repeat[key + "_values"] = values
        repeat[key + "_std"] = pstdev(values) if all(v is not None for v in values) else None
        summary["metrics"][key] = (max(values) if key == "peak_gpu_memory" else mean(values)) if complete else None
    predictions = []
    for r in runs:
        rows = records(directory / r["run_id"] / "utterance_results.jsonl")
        predictions.append({row["utterance_id"]: row["hypothesis_norm"] for row in rows})
    repeat["prediction_mismatch_count"] = (sum(sum(hyp != predictions[0][uid] for uid, hyp in pred.items())
                                               for pred, r in zip(predictions[1:], runs[1:])
                                               if not r["statistics"]["num_failed_utterances"])
                                           if not first["statistics"]["num_failed_utterances"] else None)
    summary.update(repeat_statistics=repeat, artifacts={
        "run_summaries": [r["run_id"] + "/run_summary.json" for r in runs],
        "environment": "environment.json", "resolved_config": "resolved_config.yaml"})
    return summary
