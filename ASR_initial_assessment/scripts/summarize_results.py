"""Build publication tables from registered, verified formal runs (python -m scripts.summarize_results)."""
import argparse
import csv
import fcntl
import os
import json
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.dataset import load_manifest
from benchmark.normalization import normalize
from benchmark.result_io import fingerprint, model_summary, records, result_directory, write_json
from benchmark.runner import DATA, FROZEN, PROJECT, file_hash, read_complete_run, read_protocol
from benchmark.scoring import score
from config.metrics import summarize_run

KEYS = ("overall_cer", "macro_depth_cer", "worst_depth_cer", "std_depth_cer", "rtf", "mean_latency", "peak_gpu_memory")
HEADER = ("Model", "Precision", "Overall CER (%) ↓", "Macro-depth CER (%) ↓", "Worst-depth CER (%) ↓",
          "Std-depth CER (pp) ↓", "RTF ↓", "Mean Latency (s) ↓", "Peak GPU Memory (MiB) ↓")
GROUP = ("num_utterances", "total_ref_chars", "substitutions", "deletions", "insertions", "cer", "rtf", "mean_latency")
FIGURES = ("cer_by_depth", "cer_by_sentence_type", "overall_cer", "four_cer", "cer_vs_rtf", "cer_vs_memory")


def select_directory(root, model_id, benchmark, version):
    base = result_directory(root, model_id, "benchmark", "v1", benchmark).parent
    if version is not None:
        path = result_directory(root, model_id, "benchmark", version, benchmark)
        if not path.is_dir():
            raise ValueError("unknown version: " + str(path))
        return path
    dirs = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    if len(dirs) > 1:
        raise ValueError("specify --select {}=version; found {}".format(model_id, [p.name for p in dirs]))
    return dirs[0] if dirs else None


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_experiment(path, model_id, manifest, rows, protocol="offline_v1", *, require_comparable=True):
    """Read-only replay, shared with pilot acceptance. Only the CLI selects formal experiments."""
    s = read_json(path / "summary.json")
    cfg = yaml.safe_load((path / "resolved_config.yaml").read_text())
    env = read_json(path / "environment.json")
    evaluation = read_protocol(PROJECT / "config/metrics_config.yaml")
    evaluation["benchmark"]["protocol"] = protocol
    options = evaluation["benchmark"]
    hashes = [file_hash(manifest), fingerprint(cfg), fingerprint(env), s["source_sha256"]]
    check(cfg["evaluation"] == evaluation and s["manifest_sha256"] == hashes[0]
          and s["config_sha256"] == hashes[1] and s["environment_sha256"] == hashes[2]
          and s["experiment_id"] == fingerprint(hashes), "protocol, manifest or identity mismatch")
    if (path / "experiment.json").exists():
        check(read_json(path / "experiment.json")["experiment_id"] == s["experiment_id"], "identity marker mismatch")
    model = cfg["model"]
    check(s["status"] == "complete" and s["dataset_version"] == manifest.stem
          and s["protocol"] == protocol and s["model_id"] == model_id == cfg["model_id"]
          and s["normalization_version"] == options["normalization_version"] and s["batch_size"] == 1
          and s["schema_version"] == evaluation["schema_version"]
          and s["checkpoint_id"] == model["checkpoint_id"] and s["model_revision"] == model["revision"],
          "incomplete experiment or inconsistent metadata")
    if protocol == "offline_v1" and require_comparable:
        check(s["comparable"] and not s["comparability_notes"] and model["comparability_verified"],
              "formal experiment has comparability restrictions")
    check(s["device"] == env["device"] == model["device"] == "cuda:0"
          and s["gpu_uuid"] == env["gpu_uuid"] and env["gpu_uuid"].startswith("GPU-")
          and s["gpu_total_memory_mib"] == env["gpu_total_memory_mib"]
          and env["gpu_name"] and env["driver"] and env["cuda_build"], "GPU environment mismatch")
    runs, observations = [], []
    ids = [r["utterance_id"] for r in rows]
    for rid in ("run_01", "run_02", "run_03"):
        sub = path / rid
        run = read_complete_run(sub, dict(model_id=model_id, experiment_id=s["experiment_id"]), hashes[0], rows)
        state = read_json(sub / "worker_state.json")
        runtime = state["runtime"]
        check(run["schema_version"] == s["schema_version"] and run["worker_exitcode"] == 0 and run["worker_pid"] == state["pid"]
              and s["precision"] == run["precision"] == runtime["precision"] == model["requested_precision"]
              and s["backend"] == run["backend"] == runtime["backend"] == model["backend"]
              and runtime["revision"] == model["revision"] and run["protocol"] == protocol
              and run["normalization_version"] == s["normalization_version"], rid + " runtime mismatch")
        data = records(sub / "utterance_results.jsonl")
        for row, ref in zip(data, rows):
            check(all(row[k] == ref[k] for k in ("reference", "audio_duration", "audio_sha256", "depth", "audio_path"))
                  and row["text_type"] == ref["sentence_type"], rid + " manifest row mismatch")
            reference, hyp = normalize(ref["reference"]), normalize(row["hypothesis"])
            check(reference == row["reference_norm"] and hyp == row["hypothesis_norm"]
                  and all(row[k] == v for k, v in score(reference, hyp).items()), rid + " alignment mismatch")
        memory = records(sub / "gpu_memory.jsonl")
        meta = run["memory_measurement"]
        check(meta == state["memory_measurement"] and meta["backend"] == "nvml_process_tree"
              and meta["unit"] == "MiB" and meta["num_invalid_samples"] == 0
              and meta["target_interval_ms"] == options["gpu_memory_sample_interval_ms"]
              and len(memory) == meta["num_samples"] > 0, rid + " memory metadata mismatch")
        check(all(m["valid"] and m["gpu_uuid"] == env["gpu_uuid"] and state["pid"] in m["pids"] and m["pid_bytes"]
                  and set(map(int, m["pid_bytes"])).issubset(m["pids"])
                  and sum(m["pid_bytes"].values()) == m["total_bytes"] for m in memory), rid + " NVML sample mismatch")
        check(sorted({pid for sample in memory for pid in sample["other_compute_pids"]}) == meta["other_compute_pids"],
              rid + " external process metadata mismatch")
        peak = max(m["total_bytes"] for m in memory) / 2**20
        rebuilt = summarize_run(data, ids, peak)
        check(peak == state["peak_gpu_memory"] and all(run[k] == v for k, v in rebuilt.items()), rid + " aggregate mismatch")
        runs.append(run)
        observations.append(data)
    check(len({r["worker_pid"] for r in runs}) == 3, "expected three independent worker PIDs")
    check(model_summary(path, s, runs) == s, "repeat summary mismatch")
    return s, observations, env


def grouped(model_id, observations, field):
    output = []
    for value in sorted({r[field] for r in observations[0]}):
        groups = [[r for r in rows if r[field] == value] for rows in observations]
        first = groups[0]
        counts = {k: sum(r[k] for r in first) for k in ("substitutions", "deletions", "insertions")}
        chars = sum(r["ref_chars"] for r in first)
        times = [sum(r["inference_time"] for r in g) for g in groups]
        duration = sum(r["audio_duration"] for r in first)
        output.append(dict(model_id=model_id, **{("sentence_type" if field == "text_type" else field): value},
                           num_utterances=len(first), total_ref_chars=chars, **counts, cer=sum(counts.values()) / chars * 100,
                           rtf=mean(t / duration for t in times), mean_latency=mean(t / len(first) for t in times)))
    return output


def csv_file(path, header, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def markdown(path, header, rows):
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    path.write_text("".join("| " + " | ".join(str(x) if x is not None else "—" for x in row) + " |\n"
                            for row in lines), encoding="utf8")


def figures(folder, names, summaries, depth, sentences):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir()
    def save(fig, name, ylabel):
        fig.axes[0].set_ylabel(ylabel)
        fig.tight_layout()
        fig.savefig(folder / (name + ".png"), dpi=160, bbox_inches="tight")
        plt.close(fig)

    if not summaries:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key in summaries:
        group = [r for r in depth if r["model_id"] == key]
        ax.plot([r["depth"] for r in group], [r["cer"] for r in group], "o-", label=names[key])
    ax.set_xticks(sorted({r["depth"] for r in depth}))
    ax.set_xlabel("Depth (m)")
    ax.legend()
    save(fig, "cer_by_depth", "Corpus CER (%)")
    def bars(filename, labels, series, ylabel):
        fig, ax = plt.subplots(figsize=(max(7, len(labels)*1.5), 4.8))
        indexes = np.arange(len(labels))
        width = .8 / len(series)
        for i, (label, values) in enumerate(series):
            ax.bar(indexes + (i-(len(series)-1)/2)*width, values, width, label=label)
        ax.set_xticks(indexes, labels, rotation=20, ha="right")
        if len(series) > 1:
            ax.legend()
        save(fig, filename, ylabel)

    labels = [names[key] for key in summaries]
    bars("cer_by_sentence_type", labels, [(kind.title(), [next(r["cer"] for r in sentences if
         r["model_id"] == key and r["sentence_type"] == kind) for key in summaries]) for kind in ("long", "short")],
         "Corpus CER (%)")
    if len(summaries) > 1:
        values = [s["metrics"] for s in summaries.values()]
        bars("overall_cer", labels, [("Overall", [v["overall_cer"] for v in values])], "Corpus CER (%)")
        bars("four_cer", labels, [(label, [v[k] for v in values]) for k, label in
             zip(KEYS[:4], ("Overall (%)", "Macro (%)", "Worst (%)", "SD (pp)"))], "CER (%) / SD (pp)")
        for field, name, xlabel in (("rtf", "cer_vs_rtf", "RTF"), ("peak_gpu_memory", "cer_vs_memory", "Peak GPU memory (MiB)")):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for label, v in zip(labels, values):
                ax.scatter(v[field], v["overall_cer"], label=label)
            ax.legend()
            ax.set_xlabel(xlabel)
            save(fig, name, "Overall CER (%)")


def comparison_conditions(env, warmup, allow_heterogeneous_software_env=False):
    hardware = {k: env[k] for k in ("gpu_name", "gpu_uuid", "gpu_total_memory_mib", "driver")}
    software = {k: env.get(k) for k in ("python", "cuda_build", "packages")}
    return (hardware, warmup) if allow_heterogeneous_software_env else (hardware, warmup, software)


def generate(root, registry, selections, allow_heterogeneous_software_env=False):
    rows = load_manifest(FROZEN, DATA)
    models = yaml.safe_load(registry.read_text())["models"]
    check(set(selections) <= set(models), "selection names an unregistered model")
    names = {key: cfg["model_name"] for key, cfg in models.items()}
    target = root / "_model_comparison" / FROZEN.stem
    summaries, provenance, depth, sentences = {}, {}, [], []
    conditions = None
    for key in names:
        path = select_directory(root, key, FROZEN.stem, selections.get(key))
        if path is None:
            provenance[key] = {"status": "pending"}
            continue
        entry = provenance[key] = {"source": str(path.resolve()), "config_version": path.name}
        try:
            s, observations, env = verify_experiment(path, key, FROZEN, rows)
            check(s["checkpoint_id"] == models[key]["checkpoint_id"], "registry checkpoint mismatch")
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
            entry.update(status="excluded", reason=str(exc))
            if str(exc) == "formal experiment has comparability restrictions":
                try:
                    audit, _, audit_env = verify_experiment(path, key, FROZEN, rows, require_comparable=False)
                    entry.update(accuracy_status="verified_from_raw_records", efficiency_status="pending_comparability_acceptance",
                                 efficiency_ranked=False, experiment_id=audit["experiment_id"],
                                 observed_metrics=audit["metrics"], comparability_notes=audit["comparability_notes"],
                                 software_environment=audit_env)
                except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as audit_error:
                    entry["accuracy_status"] = "unverified: " + str(audit_error)
            print("Excluded {}: {}".format(key, exc), file=sys.stderr)
            continue
        gpu = {k: env[k] for k in ("gpu_name", "gpu_uuid", "gpu_total_memory_mib", "driver", "cuda_build")}
        cfg = yaml.safe_load((path / "resolved_config.yaml").read_text())
        warmup = [r["audio_sha256"] for r in cfg["warmup"]]
        check(len(warmup) == len(set(warmup)) == cfg["evaluation"]["benchmark"]["warmup_runs"],
              "invalid warmup identity list")
        current = comparison_conditions(env, warmup, allow_heterogeneous_software_env)
        check(conditions is None or current == conditions, "incompatible GPU environments or warmups/software")
        conditions = current
        entry.update(software_environment=env, heterogeneous_software_allowed=allow_heterogeneous_software_env,
                     efficiency_interpretation="Native inference configurations on identical hardware; efficiency differences include software/backend/precision effects.")
        entry.update(status="included", experiment_id=s["experiment_id"], manifest_sha256=s["manifest_sha256"],
                     backend=s["backend"], precision=s["precision"], gpu=gpu, model_revision=s["model_revision"],
                     warmup_sha256=warmup, config_sha256=s["config_sha256"], source_sha256=s["source_sha256"],
                     normalization_version=s["normalization_version"], protocol=s["protocol"])
        summaries[key] = s
        depth.extend(grouped(key, observations, "depth"))
        sentences.extend(grouped(key, observations, "text_type"))

    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as temporary:
        stage = Path(temporary)
        table, paper = [], []
        depths = sorted({r["depth"] for r in rows})
        depth_paper = []
        for key, name in names.items():
            s = summaries.get(key)
            values = [s["metrics"][k] for k in KEYS] if s else [None]*7
            prefix = [name, s["precision"] if s else None]
            table.append(prefix + values)
            display = prefix
            if s and s["backend"] == "openai-whisper" and s["precision"] == "fp16":
                runtime = read_json(Path(provenance[key]["source"]) / "run_01/worker_state.json")["runtime"]
                if runtime.get("parameter_dtype") == "float32":
                    display = [name, "FP16/FP32 mixed (FP32 weights)"]
            paper.append(display + [format(v, fmt) if v is not None else None
                                   for v, fmt in zip(values, [".2f"]*4 + [".5f", ".4f", ".0f"])])
            by_depth = {r["depth"]: r["cer"] for r in depth if r["model_id"] == key}
            depth_paper.append([name] + [format(by_depth[d], ".2f") if d in by_depth else None for d in depths])
        csv_file(stage / "model_comparison.csv", HEADER, table)
        markdown(stage / "paper_main_table.md", HEADER, paper)
        for filename, group, data in (("depth_comparison", "depth", depth), ("sentence_type_comparison", "sentence_type", sentences)):
            fields = ("model_id", group, *GROUP)
            csv_file(stage / (filename + ".csv"), fields, ([r[f] for f in fields] for r in data))
        markdown(stage / "paper_depth_table.md", ["Model"] + ["{} m CER (%)".format(d) for d in depths], depth_paper)
        write_json(stage / "sources.json", provenance)
        csv_file(stage / "accuracy_only_diagnostics.csv", ("model_id", "accuracy_status", "efficiency_status", *KEYS),
                 ([key, value["accuracy_status"], value["efficiency_status"], *[value["observed_metrics"][k] for k in KEYS]]
                  for key, value in provenance.items() if value.get("accuracy_status") == "verified_from_raw_records"))
        figures(stage / "figures", names, summaries, depth, sentences)
        # Replace only our generated files. Discard obsolete multi-model plots after a selection changes.
        fd = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            (target / "figures").mkdir(exist_ok=True)
            for name in FIGURES:
                if not (stage / "figures" / (name + ".png")).exists():
                    (target / "figures" / (name + ".png")).unlink(missing_ok=True)
            for f in stage.rglob("*"):
                if f.is_file():
                    f.replace(target / f.relative_to(stage))
        finally:
            os.close(fd)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=PROJECT / "results")
    parser.add_argument("--registry", type=Path, default=PROJECT / "config/model_registry.yaml")
    parser.add_argument("--select", action="append", default=[], metavar="MODEL_ID=VERSION")
    parser.add_argument("--allow-heterogeneous-software-env", action="store_true")
    args = parser.parse_args()
    selections = {}
    for option in args.select:
        key, sep, value = option.partition("=")
        if not sep or not value or key in selections:
            parser.error("expected one MODEL_ID=VERSION per selection")
        selections[key] = value
    print(generate(args.results, args.registry, selections, args.allow_heterogeneous_software_env))


if __name__ == "__main__":
    main()
