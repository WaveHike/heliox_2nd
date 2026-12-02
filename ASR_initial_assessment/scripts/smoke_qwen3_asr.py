"""Instrumented shared four-WAV smoke; never reads formal audio."""
import argparse
import json
import wave
from pathlib import Path
import numpy as np
import torch
import yaml
from benchmark.adapters.qwen3_asr import Qwen3ASRAdapter
from benchmark.runner import PROJECT,environment
from benchmark.gpu_monitor import GPUMonitor
from benchmark.timing import timed_transcribe
from benchmark.result_io import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path,default=PROJECT/'development/qwen3_asr_candidate.yaml')
    parser.add_argument('--model-id',default='qwen3_asr_0_6b',choices=['qwen3_asr_0_6b','qwen3_asr_1_7b'])
    args=parser.parse_args()
    cfg=yaml.safe_load(args.registry.read_text())
    cfg=dict(cfg['defaults'],**cfg['models'][args.model_id])
    directory=PROJECT/'results'/args.model_id/'smoke/bf16'
    directory.mkdir(parents=True,exist_ok=False)
    report=dict(environment=environment('cuda:0'),rows=[])
    adapter=Qwen3ASRAdapter()
    hooks=[]
    monitor=None
    try:
        with torch.inference_mode():
            report['runtime']=adapter.load(cfg)
            engine=adapter.engine
            original_infer=engine._infer_asr
            original_generate=engine.model.generate
            evidence={}
            def infer(contexts,wavs,languages):
                evidence['chunks']=[dict(samples=len(w),dtype=str(w.dtype)) for w in wavs]
                return original_infer(contexts,wavs,languages)
            def generate(**kw):
                evidence['features']={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in kw.items() if isinstance(v,torch.Tensor)}
                out=original_generate(**kw)
                ids=out.sequences[:,kw['input_ids'].shape[1]:].tolist()[0]
                evidence['generated_tokens']=len(ids)
                evidence['last_token']=ids[-1] if ids else None
                evidence['eos_reached']=bool(ids and ids[-1] in engine.model.generation_config.eos_token_id)
                evidence['token_cap_reached']=len(ids)>=engine.max_new_tokens
                evidence['decoded_raw']=engine.processor.tokenizer.decode(ids,skip_special_tokens=False)
                return out
            engine._infer_asr=infer
            engine.model.generate=generate
            def observe(module,args,out):
                t=out[0] if isinstance(out,tuple) else out
                if isinstance(t,torch.Tensor): evidence.setdefault('module_dtypes',{})[module.__class__.__name__]=str(t.dtype)
            for name,module in engine.model.named_modules():
                if isinstance(module,torch.nn.Linear) and ('audio' in name or 'lm_head' in name): hooks.append(module.register_forward_hook(observe))
            monitor=GPUMonitor(directory/'gpu_memory.jsonl',report['environment']['gpu_uuid'])
            with monitor:
                for name in ('official_zh.wav','warmup/01.wav','warmup/03.wav','pilot/12.wav'):
                    with wave.open(str(PROJECT/'development/sensevoice'/name)) as w:
                        samples=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('float32')/32768
                    evidence={}
                    text,elapsed=timed_transcribe(adapter,samples,16000)
                    report['rows'].append(dict(file=name,input_samples=len(samples),duration=len(samples)/16000,text=text,raw_text=adapter.raw_text,elapsed=elapsed,**evidence))
                    write_json(directory/'progress.json',report)
    except Exception as exc:
        report['error']=repr(exc)
        raise
    finally:
        for h in hooks: h.remove()
        if "module" in locals(): del module
        # Drop bound-method references before testing release.
        if 'engine' in locals():
            engine.model.generate=original_generate
            engine._infer_asr=original_infer
            del engine,original_generate,original_infer
        adapter.close()
        report['cuda_allocated_after_close']=torch.cuda.memory_allocated()
        if monitor: report.update(peak_mib=monitor.peak_mib,memory_measurement=monitor.measurement)
        write_json(directory/'smoke.json',report)

if __name__=='__main__': main()
