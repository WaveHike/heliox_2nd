"""Replay archived formal runs on CPU. All output goes next to this file."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from benchmark.dataset import load_manifest
from benchmark.result_io import records
from scripts.summarize_results import (DATA, FROZEN, KEYS, comparison_conditions,
                                      verify_experiment)

ARCH = dict(sensevoice_small="CTC", paraformer_zh="CIF", paraformer_aishell2="CIF",
            wenet_conformer="Conformer / CTC+Attention", zipformer_transducer="Zipformer / Transducer",
            fireredasr2_aed="AED", fun_asr_nano_2512="音频编码器＋语言模型",
            glm_asr_nano_2512="音频编码器＋语言模型", qwen3_asr_0_6b="音频编码器＋语言模型",
            qwen3_asr_1_7b="音频编码器＋语言模型")


def csv_out(filename, rows):
    with (OUT / filename).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def stats(rows):
    s, d, i, n = (sum(r[k] for r in rows) for k in
                  ("substitutions", "deletions", "insertions", "ref_chars"))
    exact = sum(r["hypothesis_norm"] == r["reference_norm"] for r in rows)
    return dict(samples=len(rows), ref_chars=n, substitutions=s, deletions=d, insertions=i,
                cer=100 * (s+d+i)/n, exact=exact, exact_pct=100*exact/len(rows),
                empty_norm=sum(not r["hypothesis_norm"] for r in rows),
                empty_raw=sum(not r["hypothesis_raw"].strip() for r in rows),
                over_100=sum(sum(r[k] for k in ("substitutions", "deletions", "insertions")) > r["ref_chars"] for r in rows),
                hyp_chars=sum(len(r["hypothesis_norm"]) for r in rows))


def weights(cfg, key):
    path = Path(cfg["local_model_path"])
    if path.is_file():
        return [path]
    if key == "zipformer_transducer":
        return sorted((path / "exp").glob("*-epoch-12-avg-2.onnx"))
    if key.startswith(("glm_", "qwen")):
        return sorted(path.glob("*.safetensors"))
    filename = {"fireredasr2_aed":"model.pth.tar", "paraformer_aishell2":"model.pb", "wenet_conformer":"final.pt"}.get(key,"model.pt")
    return list(path.rglob(filename))


def main():
    manifest = load_manifest(FROZEN, DATA)
    assert len(manifest) == 391
    registry = yaml.safe_load((ROOT/"config/model_registry.yaml").read_text())["models"]
    old = ROOT/"results/_model_comparison"/FROZEN.stem
    old_index = read(old/"sources.json")
    old_table = {r[0]: r[2:] for r in list(csv.reader((old/"model_comparison.csv").open()))[1:]}
    old_diag = {r["model_id"]:r for r in csv.DictReader((old/"accuracy_only_diagnostics.csv").open())}
    sources, models, runs, groups, files = [], [], [], [], []
    condition = None
    ids = set()
    for path in sorted((ROOT/"results").glob("*/benchmark/*/*")):
        if not path.is_dir():
            continue
        key = path.parents[2].name
        assert key in registry and path.parent.name == FROZEN.stem
        use = key != "qwen3_asr_0_6b" or path.name == "bf16_v1"
        print("Replaying", key, path.name, flush=True)
        s, observations, env = verify_experiment(path, key, FROZEN, manifest, require_comparable=False)
        cfg = yaml.safe_load((path/"resolved_config.yaml").read_text())
        model = cfg["model"]
        assert s["experiment_id"] not in ids
        ids.add(s["experiment_id"])
        assert model["checkpoint_id"] == registry[key]["checkpoint_id"] and model["revision"] == registry[key]["revision"]
        warm = [u["audio_sha256"] for u in cfg["warmup"]]
        assert len(set(warm)) == len(warm) == 5
        cond = comparison_conditions(env,warm,True)
        assert condition is None or cond == condition
        condition = cond
        for f in sorted(path.rglob("*")):
            if f.is_file():
                files.append(dict(path=str(f.relative_to(ROOT)),bytes=f.stat().st_size,sha256=digest(f)))
        weight_files = weights(model,key)
        assert weight_files and sum(w.stat().st_size for w in weight_files) == model["weight_bytes"]
        runtimes, latency, mem, pids = [], [], [], set()
        for data, sub in zip(observations, sorted(path.glob("run_??"))):
            state = read(sub/"worker_state.json")
            runtimes.append(state["runtime"])
            pid = state["pid"]
            raw = records(sub/"gpu_memory.jsonl")
            sizes = [x["total_bytes"]/2**20 for x in raw]
            gaps = np.diff([x["monotonic_ns"] for x in raw])/1e6
            assert np.all(gaps > 0)
            other = sorted({p for x in raw for p in x["other_compute_pids"]})
            pids.update(other)
            t = [r["inference_time"] for r in data]
            assert all(math.isfinite(x) and x>0 for x in t)
            latency.extend(t)
            mem.extend(sizes)
            assert len(data) == len(set(r["utterance_id"] for r in data)) == len(manifest)
            assert all(r["speaker_id"] == ref["speaker_id"] for r,ref in zip(data,manifest))
            run = read(sub/"run_summary.json")
            assert math.isclose(sum(t),run["statistics"]["total_inference_time"])
            runs.append(dict(model_id=key,version=path.name,selected=use,run=sub.name,pid=pid,samples=len(data),
                failures=sum(r["status"]!="ok" for r in data),missing_ids=0,duplicate_ids=0,
                normalized_diffs_vs_run01=sum(a["hypothesis_norm"]!=b["hypothesis_norm"] for a,b in zip(data,observations[0])),
                raw_diffs_vs_run01=sum(a["hypothesis_raw"]!=b["hypothesis_raw"] for a,b in zip(data,observations[0])),
                empty_norm=stats(data)["empty_norm"], inference_s=sum(t), mean_s=mean(t),p50_s=np.percentile(t,50),
                p95_s=np.percentile(t,95),max_s=max(t),rtf=run["metrics"]["rtf"],peak_mib=max(sizes),
                nvml_samples=len(sizes),nvml_mean_mib=mean(sizes),gap_mean_ms=np.mean(gaps),gap_p95_ms=np.percentile(gaps,95),
                gap_max_ms=max(gaps),invalid_nvml=sum(not x["valid"] for x in raw),
                foreign_samples=sum(bool(x["other_compute_pids"]) for x in raw),foreign_pids=",".join(map(str,other))))
        assert runtimes[0] == runtimes[1] == runtimes[2]
        rt = runtimes[0]
        assert rt["parameter_count"] == model["parameter_count"]
        assert bool(s["comparable"]) == (not pids and not s["comparability_notes"])
        metrics = s["metrics"]
        first = observations[0]
        counts = stats(first)
        assert math.isclose(counts["cer"],metrics["overall_cer"])
        depth_rates=[]
        for field in ("depth","speaker_id","text_type","depth_text_type"):
            buckets=defaultdict(list)
            for r in first:
                val = (r["depth"],r["text_type"]) if field=="depth_text_type" else r[field]
                buckets[val].append(r)
            for val, data in sorted(buckets.items()):
                group=stats(data)
                if field=="depth":
                    depth_rates.append(group["cer"])
                    assert math.isclose(group["cer"],s["depth_cer"][str(val)])
                if use:
                    groups.append(dict(model_id=key,grouping=field,depth=val[0] if isinstance(val,tuple) else val if field=="depth" else "",
                        speaker_id=val if field=="speaker_id" else "",sentence_type=val[1] if isinstance(val,tuple) else val if field=="text_type" else "",**group))
        for a,b in zip((np.mean(depth_rates),np.std(depth_rates),max(depth_rates),mean(latency),max(mem)),
                       (metrics[k] for k in ("macro_depth_cer","std_depth_cer","worst_depth_cer","mean_latency","peak_gpu_memory"))):
            assert math.isclose(a,b)
        old_status=old_index[key]["status"]
        if use and old_status != "pending":
            old_vals = old_table[s["model_name"]] if old_status=="included" else [old_diag[key][k] for k in KEYS]
            assert all(math.isclose(float(x),metrics[k],rel_tol=1e-12) for x,k in zip(old_vals,KEYS))
        path_str=str(path.relative_to(ROOT))
        sources.append(dict(model_id=key,selected=use,result_path=path_str,folder_version=path.name,
            recorded_config_version=model.get("config_version"),experiment_id=s["experiment_id"],
            prior_index_status=old_status,prior_seven_metrics_check=("same" if old_status!="pending" else "no older values") if use else "alternate version",
            checkpoint=model["checkpoint_id"],model_revision=model["revision"],weight_files=[str(w) for w in weight_files],
            hashes={k:s[k] for k in ("manifest_sha256","config_sha256","environment_sha256","source_sha256")},
            warmup_hashes=warm,comparable=s["comparable"],comparability_notes=s["comparability_notes"],
            metrics=metrics,completed_runs=3,normalized_mismatches=s["repeat_statistics"]["prediction_mismatch_count"],
            foreign_pids=sorted(pids),environment=env,runtime=rt,
            decoding=model["decoding"],quantization=s["quantization"],vad=model["vad_enabled"],hotword=model["hotword_enabled"],
            external_lm=model["external_lm_enabled"],use_itn=model.get("use_itn",model.get("itn")),tf32=model.get("cuda_math_mode",rt.get("tf32_flags"))))
        if use:
            models.append(dict(model_id=key,model_name=s["model_name"],architecture="Whisper AED" if key.startswith("whisper_") else ARCH[key],
                precision=s["precision"],parameter_dtype=rt.get("parameter_dtype"),parameter_count=rt["parameter_count"],
                weight_bytes=model["weight_bytes"],backend=s["backend"],cpu_threads=env["cpu_threads"],device=s["device"],
                config_version=path.name,model_revision=s["model_revision"],experiment_id=s["experiment_id"],
                completed_runs=3,successful_samples=len(first),successful_observations=len(latency),benchmark_status=s["status"],
                comparable=s["comparable"],efficiency_status="eligible" if s["comparable"] else "diagnostic_only",result_path=path_str,
                **metrics,p50_s=np.percentile(latency,50),p95_s=np.percentile(latency,95),max_s=max(latency),
                mean_run_inference_s=sum(latency)/3,three_run_inference_s=sum(latency),real_time_multiple=1/metrics["rtf"],
                nvml_sample_mean_mib=mean(mem),gpu_utilization_pct=None,**{k:v for k,v in counts.items() if k not in ("samples","cer")}))
    assert {m["model_id"] for m in models} == set(registry) and len(models)==len(registry)
    csv_out("model_metrics.csv",sorted(models,key=lambda x:x["overall_cer"]))
    csv_out("group_metrics.csv",groups)
    csv_out("run_audit.csv",runs)
    for p in (FROZEN,FROZEN.with_suffix(".sha256"),FROZEN.with_name(FROZEN.stem+"_statistics.json"),ROOT/"config/model_registry.yaml",ROOT/"config/metrics_config.yaml",old/"sources.json",old/"model_comparison.csv",old/"accuracy_only_diagnostics.csv"):
        files.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=digest(p)))
    csv_out("source_hashes.csv",files)
    (OUT/"sources.json").write_text(json.dumps(sources,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
