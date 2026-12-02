"""Optional development-only observation; never used by benchmark.runner."""
import argparse
from collections import Counter
import json
from pathlib import Path
import wave
import numpy as np
import yaml
from benchmark.runner import PROJECT
from benchmark.adapters.qwen3_asr import Qwen3ASRAdapter


class GenerationObserver:
    def __init__(self,engine):
        self.engine=engine
        self.calls=[]

    def __enter__(self):
        self.original_infer=self.engine._infer_asr
        self.original_generate=self.engine.model.generate
        self.engine._infer_asr=self.infer
        self.engine.model.generate=self.generate
        return self

    def __exit__(self,*args):
        self.engine._infer_asr=self.original_infer
        self.engine.model.generate=self.original_generate
        self.original_infer=None
        self.original_generate=None
        self.engine=None

    def infer(self,contexts,wavs,languages):
        call=dict(chunks=[dict(samples=len(w),sample_rate=16000,duration=len(w)/16000) for w in wavs],generations=[])
        self.calls.append(call)
        outputs=self.original_infer(contexts,wavs,languages)
        call['before_parse']=outputs
        return outputs

    def generate(self,**kwargs):
        import torch
        out=self.original_generate(**kwargs)
        generated=out.sequences[:,kwargs['input_ids'].shape[1]:].detach().cpu().tolist()
        eos=self.engine.model.generation_config.eos_token_id
        if isinstance(eos,int):eos=[eos]
        entries=[]
        for ids in generated:
            ended=bool(ids and ids[-1] in (eos or []));cap=len(ids)>=self.engine.max_new_tokens
            raw=self.engine.processor.tokenizer.decode(ids,skip_special_tokens=False)
            entries.append(dict(generated_tokens=len(ids),token_ids=ids,eos_reached=ended,token_cap_reached=cap,
                termination='eos' if ended else 'token_cap' if cap else 'unknown',decoded_raw=raw,
                raw_length=len(raw),most_common_tokens=Counter(ids).most_common(5)))
        self.calls[-1]['generations'].append(dict(features={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in kwargs.items() if isinstance(v,torch.Tensor)},outputs=entries))
        return out


def main():
    import torch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path,required=True);parser.add_argument('--model-id',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    reg=yaml.safe_load(args.registry.read_text());cfg=dict(reg['defaults'],**reg['models'][args.model_id])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError(args.output)
    report=dict(model_id=args.model_id,scope='Independent development audio only; not benchmark timing',rows=[])
    a=Qwen3ASRAdapter()
    try:
        with torch.inference_mode():
            report['runtime']=a.load(cfg)
            with GenerationObserver(a.engine) as observer:
                for i in range(1,13):
                    file=PROJECT/'development/sensevoice/pilot'/('%02d.wav'%i)
                    with wave.open(str(file)) as w:samples=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('float32')/32768
                    text=a.transcribe(samples,16000);a.synchronize()
                    call=observer.calls[-1];call.update(file=str(file),input_samples=len(samples),final_text=text,final_length=len(text))
                    report['rows'].append(call)
    finally:a.close()
    report['cuda_allocated_after_close']=torch.cuda.memory_allocated()
    with args.output.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)

if __name__=='__main__':main()
