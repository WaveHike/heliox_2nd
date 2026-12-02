"""Read-only raw-record audit. Writes separate diagnostic artifacts only."""
import json,re,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from benchmark.runner import PROJECT,FROZEN,DATA
from benchmark.dataset import load_manifest
from scripts.summarize_results import verify_experiment


def totals(rows):
    out=dict(n=len(rows),ref=sum(r['ref_chars'] for r in rows))
    for k in ('substitutions','deletions','insertions'):out[k]=sum(r[k] for r in rows)
    out['cer']=100*sum(out[k] for k in ('substitutions','deletions','insertions'))/out['ref']
    return out


def repeat(text):
    matches=list(re.finditer(r'(.{1,128}?)\1{2,}',text))
    if not matches:return None
    m=max(matches,key=lambda m:len(m[0]))
    return dict(pattern=m[1],repeats=len(m[0])//len(m[1]),span=len(m[0]))


def main():
    path=PROJECT/'results/qwen3_asr_0_6b/benchmark/heliox1_benchmark_v1/bf16_v1'
    frozen=load_manifest(FROZEN,DATA)
    s,obs,env=verify_experiment(path,'qwen3_asr_0_6b',FROZEN,frozen,require_comparable=False)
    rows=obs[0]; overall=totals(rows); groups={}
    for field in ('depth','text_type','speaker_id'):
        groups[field]={str(v):totals([r for r in rows if r[field]==v]) for v in sorted({r[field] for r in rows})}
        for key in ('n','ref','substitutions','deletions','insertions'):assert sum(g[key] for g in groups[field].values())==overall[key]
    special=next(r for r in rows if r['utterance_id']=='LongSentences/44m/ren/noisy_1')
    anomaly=dict(id=special['utterance_id'],reference_length=special['ref_chars'],prediction_length=len(special['hypothesis_norm']),**{k:special[k] for k in ('substitutions','deletions','insertions')},cer=totals([special])['cer'],reference=special['reference_norm'],prediction=special['hypothesis_norm'],repetition=repeat(special['hypothesis_norm']),times=[next(r['inference_time'] for r in o if r['utterance_id']==special['utterance_id']) for o in obs],predictions_identical=len({next(r['hypothesis_norm'] for r in o if r['utterance_id']==special['utterance_id']) for o in obs})==1,insertion_contribution_percent=100*special['insertions']/overall['insertions'])
    sensitivity={'label':'Diagnostic sensitivity only; does not replace official 391-item CER','overall_excluding_sample':totals([r for r in rows if r is not special]),'44m_excluding_sample':totals([r for r in rows if r['depth']==44 and r is not special]),'sample_error_contribution_overall_pp':100*sum(special[k] for k in ('substitutions','deletions','insertions'))/overall['ref'],'sample_error_contribution_44m_pp':100*sum(special[k] for k in ('substitutions','deletions','insertions'))/groups['depth']['44']['ref']}
    runs=[]
    for i,o in enumerate(obs,1):
        raw=[json.loads(x) for x in (path/('run_%02d'%i)/'gpu_memory.jsonl').read_text().splitlines()]
        times=[r['inference_time'] for r in o]; slow=[r for r in o if 35<=r['inference_time']<=42];short=[r for r in slow if len(r['hypothesis_norm'])<=2]
        gaps=np.diff([r['monotonic_ns'] for r in raw])/1e6
        runs.append(dict(run=i,n=len(o),latency_percentiles=dict(zip(['min','p50','p90','p95','p99','max'],map(float,np.percentile(times,[0,50,90,95,99,100])))),slow_35_42_count=len(slow),slow_35_42_short_count=len(short),slow_by_type=dict(Counter(r['text_type'] for r in slow)),slow_by_depth=dict(Counter(r['depth'] for r in slow)),slow_output_lengths=dict(Counter(len(r['hypothesis_norm']) for r in slow)),slow_time_share_percent=100*sum(r['inference_time'] for r in slow)/sum(times),slow_short_time_share_percent=100*sum(r['inference_time'] for r in short)/sum(times),audio_latency_pearson=float(np.corrcoef([r['audio_duration'] for r in o],times)[0,1]),output_length_latency_pearson=float(np.corrcoef([len(r['hypothesis_norm']) for r in o],times)[0,1]),slow_samples=[dict(id=r['utterance_id'],duration=r['audio_duration'],latency=r['inference_time'],output_length=len(r['hypothesis_norm']),text=r['hypothesis_norm']) for r in slow],nvml_interval_ms=dict(mean=float(gaps.mean()),p50=float(np.median(gaps)),p95=float(np.percentile(gaps,95)),max=float(gaps.max())),foreign_pids=sorted({pid for r in raw for pid in r['other_compute_pids']}),foreign_samples=sum(bool(r['other_compute_pids']) for r in raw),invalid_samples=sum(not r['valid'] for r in raw)))
    diagnostics=dict(model_id=s['model_id'],source=str(path),experiment_id=s['experiment_id'],status=s['status'],accuracy_status='verified_from_raw_records',efficiency_status='unqualified_gpu_interference',comparable=s['comparable'],metrics_observed=s['metrics'],prediction_mismatch_count=s['repeat_statistics']['prediction_mismatch_count'],manifest_sha256=s['manifest_sha256'],overall=overall,groups=groups,counts=dict(empty=sum(not r['hypothesis_norm'] for r in rows),single_character=sum(len(r['hypothesis_norm'])==1 for r in rows),exact=sum(r['reference_norm']==r['hypothesis_norm'] for r in rows),cer_over_100=sum(totals([r])['cer']>100 for r in rows)),error_shares_percent={k:100*overall[k]/sum(overall[x] for x in ('substitutions','deletions','insertions')) for k in ('substitutions','deletions','insertions')},repeated_samples=[dict(id=r['utterance_id'],**repeat(r['hypothesis_norm'])) for r in rows if repeat(r['hypothesis_norm'])],anomalous_sample=anomaly,sensitivity=sensitivity,runs=runs,historical_generation_tokens='UNKNOWN; not saved in historical records',historical_eos='UNKNOWN; not saved in historical records')
    folder=PROJECT/'results/_model_comparison/heliox1_benchmark_v1';stem='qwen3_asr_0_6b_bf16_v1_analysis'
    with (folder/(stem+'.json')).open('x') as f:json.dump(diagnostics,f,ensure_ascii=False,indent=2)
    lines=['# Qwen3-ASR-0.6B bf16_v1 原始记录复核','',f'实验 {s["experiment_id"]}。三个 run 各391条，失败0；标准化预测差异0。冻结清单 SHA-256：{s["manifest_sha256"]}。','', '准确性经原始记录独立复算；效率及显存仅为观测值。历史 comparable=false 保持不变，不进入已验收效率排名。','', '## 七指标与总计','', '```json',json.dumps(dict(metrics=s['metrics'],overall=overall,counts=diagnostics['counts'],error_shares_percent=diagnostics['error_shares_percent']),ensure_ascii=False,indent=2),'```']
    for field,data in groups.items():
        lines+=['',f'## {field} 分组','', '| 组 | N | 参考字数 | S | D | I | CER (%) |','|---|---:|---:|---:|---:|---:|---:|']
        lines += [f'| {v} | {g["n"]} | {g["ref"]} | {g["substitutions"]} | {g["deletions"]} | {g["insertions"]} | {g["cer"]:.6f} |' for v,g in data.items()]
    lines+=['','各分组 N、参考字数和 S/D/I 累加均与全局一致。','', '## 重复生成重点样本','', '```json',json.dumps(anomaly,ensure_ascii=False,indent=2),'```','','## 敏感性分析（不是正式 CER）','','```json',json.dumps(sensitivity,ensure_ascii=False,indent=2),'```','','## 耗时和显存原始日志统计','']
    for r in runs:lines+=['```json',json.dumps({k:v for k,v in r.items() if k!='slow_samples'},ensure_ascii=False,indent=2),'```']
    lines+=['','全部异常耗时样本、输出长度和重复模式详见同名 JSON。慢样本定义为35≤耗时≤42秒，极短为归一化输出≤2字；相关系数为 Pearson 描述统计，不代表因果。','','## 源码机制、观测与未知','','观测：历史只保存官方接口解析后的文本，hypothesis_raw 也不是原始 token 解码；无法从这些记录恢复生成 token 数、EOS 或终止原因。','','安装版本 qwen-asr 0.0.6 的 inference/utils.py 中 parse_asr_output 在强制语言分支之前调用 detect_and_fix_repetitions：连续同字超过20次压为1字；长度≤20的短模式达到20次也可能压缩。因此长时间生成重复 token、最终只保留一字在机制上可发生。inference/qwen3_asr.py 先 generate(max_new_tokens=1024)，再 batch_decode(skip_special_tokens=True)，之后解析；达到上限、特殊 token 丢弃和重复压缩都可能造成耗时与最终字符数脱钩。','','推测：35–42秒极短输出可能源于上限或重复压缩；历史无 token/EOS 证据，不能认定。仅对独立开发音频增加观测，不重跑历史异常音频，不调整正式参数。','','原始 summary、预测及NVML日志均未改动。']
    with (folder/(stem+'.md')).open('x') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in diagnostics.items() if k in ('metrics_observed','counts','overall','sensitivity')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
