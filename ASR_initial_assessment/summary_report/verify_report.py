"""Independent read-only cross-check of the published tables and archival copies."""
import csv
import hashlib
import json
import math
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from PIL import Image
from rapidfuzz.distance import Levenshtein

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from benchmark.normalization import normalize


def csvrows(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def readlines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def same(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-11),(x,y)


def percentile(values,p):
    vals=sorted(values)
    index=p*(len(vals)-1)
    lo=math.floor(index)
    return vals[lo]+(index-lo)*(vals[math.ceil(index)]-vals[lo])


def check_stats(rows,entry,cer_key="cer"):
    for k in ("substitutions","deletions","insertions","ref_chars"):
        same(sum(r[k] for r in rows),entry[k])
    n=sum(r["ref_chars"] for r in rows)
    err=sum(sum(r[k] for k in ("substitutions","deletions","insertions")) for r in rows)
    same(100*err/n,entry[cer_key])
    for field,value in dict(exact=sum(r["reference_norm"]==r["hypothesis_norm"] for r in rows),
                            empty_norm=sum(not r["hypothesis_norm"] for r in rows),
                            empty_raw=sum(not r["hypothesis_raw"].strip() for r in rows),
                            hyp_chars=sum(len(r["hypothesis_norm"]) for r in rows),
                            over_100=sum(Levenshtein.distance(r["reference_norm"],r["hypothesis_norm"])>r["ref_chars"] for r in rows)).items():
        same(value,entry[field])
    same(100*int(entry["exact"])/len(rows),entry["exact_pct"])
    return 100*err/n


def main():
    m={r["model_id"]:r for r in csvrows(OUT/"model_metrics.csv")}
    groups=csvrows(OUT/"group_metrics.csv")
    runs=csvrows(OUT/"run_audit.csv")
    src=json.loads((OUT/"sources.json").read_text())
    h=csvrows(OUT/"source_hashes.csv")
    for item in h:
        blob=(ROOT/item["path"]).read_bytes()
        assert len(blob)==int(item["bytes"]) and hashlib.sha256(blob).hexdigest()==item["sha256"]
    manifest=readlines(ROOT/"manifests/heliox1_benchmark_v1.jsonl")
    report=(OUT/"Heliox_ASR_Benchmark_Final_Analysis_Report.md").read_text()
    for target in re.findall(r'\]\(([^)]+)\)', report):
        assert (OUT/target).exists(),target
    byname=defaultdict(list)
    for line in report.splitlines():
        if line.startswith("| "):
            cells=[c.strip() for c in line.strip().strip("|").split("|")]
            for cell in cells[:2]:
                byname[cell].append(cells)
    def printed(row):
        assert row in byname[row[0]] or row in byname[row[1]],row
    utterances=0
    qwen_predictions=[]
    for s in src:
        k=s["model_id"]
        path=ROOT/s["result_path"]
        data=[]
        sizes=[]
        for sub in sorted(path.glob("run_??")):
            a=readlines(sub/"utterance_results.jsonl")
            assert len(a)==len(manifest)
            for row,ref in zip(a,manifest):
                assert row["utterance_id"]==ref["utterance_id"] and row["status"]=="ok"
                ed=Levenshtein.distance(normalize(ref["reference"]),normalize(row["hypothesis"]))
                assert ed==sum(row[f] for f in ("substitutions","deletions","insertions"))
            data.append(a)
            utterances+=len(a)
            rr=next(x for x in runs if (x["model_id"],x["version"],x["run"])==(k,path.name,sub.name))
            memory=readlines(sub/"gpu_memory.jsonl")
            v=[sum(x["pid_bytes"].values())/1048576 for x in memory]
            sizes.extend(v)
            same(max(v),rr["peak_mib"])
            same(mean(v),rr["nvml_mean_mib"])
            assert int(rr["foreign_samples"])==sum(bool(x["other_compute_pids"]) for x in memory)
        first=data[0]
        if k=="qwen3_asr_0_6b":
            qwen_predictions.append([row["hypothesis_norm"] for row in first])
        if not s["selected"]:
            continue
        x=m[k]
        assert x["experiment_id"]==s["experiment_id"] and x["result_path"]==s["result_path"]
        check_stats(first,x,"overall_cer")
        t=[a["inference_time"] for obs in data for a in obs]
        dur=sum(ref["audio_duration"] for ref in manifest)
        for key,value in dict(rtf=sum(t)/(3*dur),mean_latency=mean(t),p50_s=percentile(t,.5),
                              p95_s=percentile(t,.95),max_s=max(t),three_run_inference_s=sum(t),
                              mean_run_inference_s=sum(t)/3,peak_gpu_memory=max(sizes),
                              real_time_multiple=3*dur/sum(t),nvml_sample_mean_mib=mean(sizes)).items():
            same(x[key],value)
        rates={}
        gp={}
        for entry in [r for r in groups if r["model_id"]==k]:
            filt={field:value for field,value in (("depth",entry["depth"]),("speaker_id",entry["speaker_id"]),("text_type",entry["sentence_type"])) if value}
            rows=[row for row in first if all(str(row[field])==value for field,value in filt.items())]
            same(len(rows),entry["samples"])
            cer=check_stats(rows,entry)
            gp[tuple(filt.items())]=entry
            if entry["grouping"]=="depth":
                rates[int(entry["depth"])]=cer
        for fld,v in zip(("macro_depth_cer","std_depth_cer","worst_depth_cer"),(mean(rates.values()),pstdev(rates.values()),max(rates.values()))):
            same(x[fld],v)
        name=x["model_name"]
        rank=1+sum(float(y["overall_cer"])<float(x["overall_cer"]) for y in m.values())
        fmt=lambda f,n: format(float(x[f]),"."+str(n)+"f")
        status="通过" if s["comparable"] else "仅观察"
        printed([str(rank),name,x["architecture"],x["precision"].upper(),f'{int(x["parameter_count"])/1e6:.3f}',
                 *[fmt(f,4) for f in ("overall_cer","macro_depth_cer","worst_depth_cer","std_depth_cer")],
                 fmt("rtf",6),fmt("mean_latency",5),fmt("p95_s",5),fmt("peak_gpu_memory",0),status])
        printed([name,*[f"{rates[d]:.3f}" for d in sorted(rates)],f"{rates[max(rates)]-rates[min(rates)]:+.3f}"])
        printed([name,*[x[f] for f in ("substitutions","deletions","insertions","hyp_chars","empty_raw","empty_norm","exact")],fmt("exact_pct",3),x["over_100"]])
        eligible=[y for y in m.values() if y['comparable']=='True']
        def position(key):
            return str(1+sum(float(y[key])<float(x[key]) for y in eligible))
        printed([name,position('rtf') if s['comparable'] else '仅观察',position('p95_s') if s['comparable'] else '—',
                 *[fmt(f,5) for f in ("p50_s","p95_s","max_s")],*[fmt(f,3) for f in ("mean_run_inference_s","three_run_inference_s","real_time_multiple","nvml_sample_mean_mib")],
                 f'{int(x["weight_bytes"])/2**20:.3f}'])
        def subrate(*fields):
            return float(gp[fields]['cer'])
        short=subrate(('text_type','short'))
        long=subrate(('text_type','long'))
        printed([name,*[f"{subrate(('speaker_id',sp)):.3f}" for sp in sorted({r["speaker_id"] for r in first})],f'{long:.3f}',f'{short:.3f}',f'{short-long:+.3f}'])
        printed([name,*[gp[(('text_type',t),)][f] for t in ('long','short') for f in ('substitutions','deletions','insertions')]])
        printed([name,*[" / ".join(f"{subrate(('depth',str(d)),('text_type',t)):.3f}" for t in ('long','short')) for d in sorted(rates)]])
        printed([k,name,f'[{path.name}](../{s["result_path"]}/)','3 × 391',x['backend'],status])
        printed([name,path.name,s['environment']['packages']['torch']+' / '+s['environment']['cuda_build'],'`'+s['model_revision']+'`'])
    assert qwen_predictions[0]==qwen_predictions[1]
    legacy=ROOT/"results/_model_comparison/heliox1_benchmark_v1"
    old_group_rows=0
    for filename,field in (("depth_comparison.csv","depth"),("sentence_type_comparison.csv","sentence_type")):
        for prev in csvrows(legacy/filename):
            grp=next(g for g in groups if (g["model_id"],g[field],g["grouping"])==(prev["model_id"],prev[field],"depth" if field=="depth" else "text_type"))
            for a,b in [('samples','num_utterances'),('ref_chars','total_ref_chars'),('cer','cer'),*((v,v) for v in ['substitutions','deletions','insertions'])]:
                same(grp[a],prev[b])
            old_group_rows+=1
    archives=[]
    for arc in sorted((ROOT/"results").glob("*/benchmark/*/*.tar.xz")):
        matched=set()
        with tarfile.open(arc,"r|xz") as tar:
            for item in tar:
                if item.isfile():
                    local=arc.parent/item.name
                    assert local.is_file() and local.read_bytes()==tar.extractfile(item).read()
                    matched.add(local)
        archives.append((str(arc.relative_to(ROOT)),len(matched)))
    for p in (OUT/'figures').glob("*.png"):
        with Image.open(p) as im:
            im.verify()
    print("Formal versions:",len(src),"models:",len(m),"run records:",len(runs),"utterance alignments:",utterances)
    print("Raw file hashes:",len(h),"group rows:",len(groups),"matched legacy group rows:",old_group_rows)
    print("Archived copy files identical:",archives)
    print("CSV, Markdown model tables, links, PNG decoding and independent raw calculations: PASS")


if __name__=="__main__":
    main()
