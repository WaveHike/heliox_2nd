"""Assemble verifiable engineering evidence; no model loading or inference."""
import json,hashlib,yaml
from pathlib import Path
from benchmark.runner import PROJECT
from scripts.analyze_qwen_formal import repeat


def main():
    key='qwen3_asr_1_7b';base=PROJECT/'results'/key
    pilot=base/'pilot/bf16_v1';smoke=json.loads((base/'smoke/bf16/smoke.json').read_text())
    diag=json.loads((base/'smoke/bf16/generation_diagnostics.json').read_text())
    verification=json.loads((pilot/'pilot_verification.json').read_text())
    summary=json.loads((pilot/'summary.json').read_text())
    config=yaml.safe_load((pilot/'resolved_config.yaml').read_text())
    observations=[[json.loads(x) for x in (pilot/('run_%02d'%i)/'utterance_results.jsonl').read_text().splitlines()] for i in range(1,4)]
    all_token_outputs=[o for r in diag['rows'] for g in r['generations'] for o in g['outputs']]
    assert all(o['eos_reached'] and not o['token_cap_reached'] for o in all_token_outputs)
    assert len(smoke['rows'])==4 and len(diag['rows'])==12
    match=all(d['final_text'].strip()==r['hypothesis'] for obs in observations for d,r in zip(diag['rows'],obs))
    assert match
    before=json.loads((PROJECT/'development/qwen3_asr_1_7b_evidence/historical_formal_sha256.json').read_text())
    historical=PROJECT/'results/qwen3_asr_0_6b/benchmark/heliox1_benchmark_v1/bf16_v1'
    after={str(f.relative_to(historical)):hashlib.sha256(f.read_bytes()).hexdigest() for f in historical.rglob('*') if f.is_file()}
    assert before==after
    longest=smoke['rows'][-1]
    counts=dict(empty=sum(not r['hypothesis_norm'] for r in observations[0]),single_character=sum(len(r['hypothesis_norm'])==1 for r in observations[0]),max_latency=max(r['inference_time'] for obs in observations for r in obs),latencies_over_35=sum(r['inference_time']>=35 for obs in observations for r in obs),repetitions=[dict(id=r['utterance_id'],**repeat(r['hypothesis_norm'])) for r in observations[0] if repeat(r['hypothesis_norm'])])
    report=dict(status='engineering_accepted_with_documented_limits',model_id=key,assets=json.loads((PROJECT/'model_assets/Qwen3-ASR-1.7B/assets.json').read_text()),runtime=smoke['runtime'],pilot=verification,pilot_generation_caveat='Token counts/EOS observed in a separate development-only diagnostic run; final predictions match all three uninstrumented pilot workers. Actual timed-worker token counts were not recorded.',diagnostic_matches_pilot=match,diagnostic_max_tokens=max(o['generated_tokens'] for o in all_token_outputs),diagnostic_all_eos=True,diagnostic_cap_count=0,counts=counts,longest=longest,smoke_peak_mib=smoke['peak_mib'],smoke_cuda_bytes_after_close=smoke['cuda_allocated_after_close'],config=config['model'],historical_formal_unchanged=True,formal_inference_executed=False,limitations=['Synthetic development speech does not establish heliox-domain superiority.','Longest input is complete but transcript omits content; normal EOS and no cap do not prove semantic completeness.','Instrumented smoke retains approximately 9.13 MiB allocated after close; worker exit must release the CUDA context.','BF16 parameters/features/observed Linear outputs; native internal mixed arithmetic is unchanged.','Historical 0.6B token/EOS details cannot be reconstructed from parsed predictions.','No 0.6B remediation inference and no 1.7B formal 391-item inference performed.'])
    out=PROJECT/'development/qwen3_asr_1_7b_acceptance.json'
    with out.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(dict(metrics=summary['metrics'],counts=counts,diagnostic_max_tokens=report['diagnostic_max_tokens']),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
