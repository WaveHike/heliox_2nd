"""Read-only engineering acceptance and overlap checks."""
import argparse
import hashlib,json,wave
from pathlib import Path
from benchmark.runner import PROJECT,FROZEN,DATA
from benchmark.dataset import load_pilot_manifest,load_manifest
from scripts.summarize_results import verify_experiment


def pcm(path):
    with wave.open(str(path)) as w: return hashlib.sha256(w.readframes(w.getnframes())).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-id',default='qwen3_asr_0_6b',choices=['qwen3_asr_0_6b','qwen3_asr_1_7b'])
    args=parser.parse_args()
    dev=PROJECT/'development/sensevoice/sensevoice_dev.jsonl'
    rows=load_pilot_manifest(dev,dev.parent,FROZEN)
    path=PROJECT/'results'/args.model_id/'pilot/bf16_v1'
    s,obs,env=verify_experiment(path,args.model_id,dev,rows,'pilot_v1')
    sets=[{pcm(dev.parent/r['audio_path']) for r in rows},{pcm(p) for p in (dev.parent/'warmup').glob('*.wav')},{pcm(DATA/r['audio_path']) for r in load_manifest(FROZEN,DATA)}]
    overlaps=[len(sets[a]&sets[b]) for a,b in [(0,1),(0,2),(1,2)]]
    assert overlaps==[0,0,0]
    assert all(len(o)==12 and all(r['status']=='ok' for r in o) for o in obs)
    assert len({tuple(r['hypothesis_norm'] for r in o) for o in obs})==1
    monitoring=[]
    for d in sorted(path.glob('run_*')):
        state=json.loads((d/'worker_state.json').read_text())
        assert state['memory_measurement']['num_invalid_samples']==0
        assert state['memory_measurement']['other_compute_pids']==[]
        raw=[json.loads(x) for x in (d/'gpu_memory.jsonl').read_text().splitlines()]
        diffs=sorted((b['monotonic_ns']-a['monotonic_ns'])/1e6 for a,b in zip(raw,raw[1:]))
        monitoring.append(dict(run=d.name,mean_ms=sum(diffs)/len(diffs),p95_ms=diffs[int(.95*(len(diffs)-1))],max_ms=max(diffs),measurement=state['memory_measurement']))
    a=json.loads((PROJECT/'development/scoring_SEWATER.json').read_text());b=json.loads((PROJECT/'development/scoring_Qwen3ASR.json').read_text())
    assert a['rows']==b['rows']
    report=dict(metrics=s['metrics'],repeat_statistics=s['repeat_statistics'],pcm_overlap_counts=overlaps,scoring_cases=len(a['rows']),scoring_identical=True,unicode_universe_identical=a['unicode_behavior_sha256']==b['unicode_behavior_sha256'],monitoring=monitoring)
    with (path/'pilot_verification.json').open('x') as stream: json.dump(report,stream,indent=2)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
