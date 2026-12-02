"""Replay Fun-ASR-Nano results from raw predictions and NVML, never inference."""
import argparse,json,hashlib,wave,math
from pathlib import Path
import numpy as np
from benchmark.runner import PROJECT,FROZEN,DATA
from benchmark.dataset import load_manifest,load_pilot_manifest
from scripts.summarize_results import verify_experiment


def pcm(p):
    with wave.open(str(p)) as f:return hashlib.sha256(f.readframes(f.getnframes())).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['pilot','benchmark'],required=True);args=parser.parse_args()
    pilot=args.stage=='pilot';dev=PROJECT/'development/sensevoice/sensevoice_dev.jsonl'
    manifest=dev if pilot else FROZEN;root=dev.parent if pilot else DATA
    rows=load_pilot_manifest(dev,dev.parent,FROZEN) if pilot else load_manifest(FROZEN,DATA)
    directory=PROJECT/'results/fun_asr_nano_2512'/args.stage
    if not pilot:directory=directory/FROZEN.stem
    directory=directory/'fp32_v1'
    s,obs,env=verify_experiment(directory,'fun_asr_nano_2512',manifest,rows,'pilot_v1' if pilot else 'offline_v1')
    assert all(len(o)==len(rows) and all(r['status']=='ok' for r in o) for o in obs)
    assert s['repeat_statistics']['prediction_mismatch_count']==0
    raw_stats=[];peaks=[]
    for number in range(1,4):
        folder=directory/('run_%02d'%number);state=json.loads((folder/'worker_state.json').read_text())
        assert state['runtime']['parameter_dtype']=='torch.float32'
        samples=[json.loads(x) for x in (folder/'gpu_memory.jsonl').read_text().splitlines()]
        assert samples and all(x['valid'] and not x['other_compute_pids'] for x in samples)
        gaps=np.diff([x['monotonic_ns'] for x in samples])/1e6
        peak=max(x['total_bytes'] for x in samples)/2**20;peaks.append(peak)
        raw_stats.append(dict(run=number,num_samples=len(samples),invalid=0,foreign_pids=[],interval_ms=dict(mean=float(gaps.mean()),p95=float(np.percentile(gaps,95)),max=float(gaps.max())),peak_mib=peak))
    first=obs[0];ref=sum(r['ref_chars'] for r in first);errors=sum(sum(r[k] for k in ('substitutions','deletions','insertions')) for r in first)
    depths=[]
    for depth in sorted({r['depth'] for r in first}):
        group=[r for r in first if r['depth']==depth];depths.append(100*sum(sum(r[k] for k in ('substitutions','deletions','insertions')) for r in group)/sum(r['ref_chars'] for r in group))
    average=sum(depths)/len(depths)
    independent=dict(overall_cer=100*errors/ref,macro_depth_cer=average,worst_depth_cer=max(depths),std_depth_cer=math.sqrt(sum((x-average)**2 for x in depths)/len(depths)),rtf=sum(sum(r['inference_time'] for r in o)/sum(r['audio_duration'] for r in o) for o in obs)/3,mean_latency=sum(sum(r['inference_time'] for r in o)/len(o) for o in obs)/3,peak_gpu_memory=max(peaks))
    assert all(math.isclose(v,s['metrics'][k],rel_tol=1e-12,abs_tol=1e-10) for k,v in independent.items())
    groups=[{pcm(dev.parent/r['audio_path']) for r in load_pilot_manifest(dev,dev.parent,FROZEN)},{pcm(f) for f in (dev.parent/'warmup').glob('*.wav')},{pcm(DATA/r['audio_path']) for r in load_manifest(FROZEN,DATA)}]
    overlaps=[len(groups[a]&groups[b]) for a,b in [(0,1),(0,2),(1,2)]];assert overlaps==[0,0,0]
    report=dict(stage=args.stage,experiment_id=s['experiment_id'],manifest_sha256=s['manifest_sha256'],metrics=s['metrics'],independently_recomputed=independent,prediction_mismatches=0,counts_per_run=[len(o) for o in obs],pcm_overlap_counts=overlaps,nvml=raw_stats,empty=sum(not r['hypothesis_norm'] for r in first),single_character=sum(len(r['hypothesis_norm'])==1 for r in first),max_latency=max(r['inference_time'] for o in obs for r in o))
    with (directory/'verification.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
