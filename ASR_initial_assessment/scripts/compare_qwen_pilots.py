"""Compare engineering pilots only, never formal tables."""
import json
from pathlib import Path
import yaml
from benchmark.runner import PROJECT,FROZEN
from benchmark.dataset import load_pilot_manifest
from scripts.summarize_results import verify_experiment


def main():
    manifest=PROJECT/'development/sensevoice/sensevoice_dev.jsonl'
    rows=load_pilot_manifest(manifest,manifest.parent,FROZEN)
    summaries={};configs={};observations={};environments={}
    for key in ('qwen3_asr_0_6b','qwen3_asr_1_7b'):
        p=PROJECT/'results'/key/'pilot/bf16_v1'
        s,o,e=verify_experiment(p,key,manifest,rows,'pilot_v1')
        summaries[key]=s;observations[key]=o;environments[key]=e
        configs[key]=yaml.safe_load((p/'resolved_config.yaml').read_text())
    a,b=configs.values()
    assert a['evaluation']==b['evaluation'] and a['warmup']==b['warmup']
    for field in ('backend','batch_size','requested_precision','decoding','device','language','task','quantization','hotword_enabled','vad_enabled','external_lm_enabled'):
        assert a['model'][field]==b['model'][field],field
    assert environments['qwen3_asr_0_6b']==environments['qwen3_asr_1_7b']
    differences={k:[a['model'].get(k),b['model'].get(k)] for k in sorted(set(a['model'])|set(b['model'])) if a['model'].get(k)!=b['model'].get(k)}
    data={}
    for key,s in summaries.items():
        rows=observations[key][0]
        runtime=json.loads((PROJECT/'results'/key/'pilot/bf16_v1/run_01/worker_state.json').read_text())['runtime']
        data[key]=dict(metrics=s['metrics'],parameter_count=runtime['parameter_count'],weight_bytes=configs[key]['model']['weight_bytes'],maximum_latency=max(r['inference_time'] for o in observations[key] for r in o),empty=sum(not r['hypothesis_norm'] for r in rows),single_character=sum(len(r['hypothesis_norm'])==1 for r in rows),longest_prediction=max(rows,key=lambda r:r['audio_duration'])['hypothesis'],prediction_mismatch_count=s['repeat_statistics']['prediction_mismatch_count'])
    report=dict(scope='Synthetic engineering development audio; not evidence of heliox-domain superiority',comparison=data,configuration_differences=differences)
    out=PROJECT/'development/qwen3_asr_1_7b_pilot_comparison.json'
    with out.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
