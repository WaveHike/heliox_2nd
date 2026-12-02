"""Independent shared-WAV Smoke, with generation observation outside formal runner."""
import json,wave
import numpy as np
import torch,yaml
from benchmark.adapters.fun_nano import FunNanoAdapter
from benchmark.runner import PROJECT,environment
from benchmark.gpu_monitor import GPUMonitor
from benchmark.result_io import write_json
from benchmark.timing import timed_transcribe


def main():
    cfg=yaml.safe_load((PROJECT/'development/fun_nano_candidate.yaml').read_text());cfg=dict(cfg['defaults'],**cfg['models']['fun_asr_nano_2512'])
    out=PROJECT/'results/fun_asr_nano_2512/smoke/fp32';out.mkdir(parents=True,exist_ok=False)
    report=dict(environment=environment('cuda:0'),rows=[],timing_note='Instrumented development Smoke; not formal efficiency evidence')
    adapter=FunNanoAdapter();handles=[];monitor=None;events={};original=None
    try:
        with torch.inference_mode():
            report['runtime']=adapter.load(cfg)
            tokenizer=adapter.options['tokenizer'];model=adapter.engine
            original=model.llm.generate
            def generate(**kw):
                value=original(**kw)
                ids=value.sequences if hasattr(value,'sequences') else value
                tokens=ids.detach().cpu().tolist()[0]
                eos=model.llm.generation_config.eos_token_id
                if isinstance(eos,int):eos=[eos]
                events['generation']=dict(tokens=len(tokens),token_ids=tokens,eos_reached=bool(tokens and tokens[-1] in eos),cap_reached=len(tokens)>=kw['max_new_tokens'],max_new_tokens=kw['max_new_tokens'],do_sample=kw.get('do_sample'),num_beams=kw.get('num_beams'),raw_decoded=tokenizer.batch_decode(ids,skip_special_tokens=False)[0],input_embedding_shape=list(kw['inputs_embeds'].shape))
                return value
            model.llm.generate=generate
            def frontend_hook(module,inputs,output):
                events['frontend']=dict(input_samples=int(inputs[1][0]),feature_frames=int(output[1][0]),shape=list(output[0].shape),dtype=str(output[0].dtype))
            def encoder_hook(module,inputs,output):
                events.setdefault('encoder',[]).append(dict(input_frames=int(inputs[1][0]),input_shape=list(inputs[0].shape),input_dtype=str(inputs[0].dtype),output_frames=int(output[1][0]),output_dtype=str(output[0].dtype)))
            def logits_hook(module,inputs,output):events['logits_dtype']=str(output.dtype)
            handles.append(adapter.options['frontend'].register_forward_hook(frontend_hook))
            handles.append(model.audio_encoder.register_forward_hook(encoder_hook))
            handles.append(model.llm.lm_head.register_forward_hook(logits_hook))
            monitor=GPUMonitor(out/'gpu_memory.jsonl',report['environment']['gpu_uuid'])
            with monitor:
                for name in ['official_zh.wav','warmup/01.wav','warmup/03.wav','pilot/12.wav']:
                    with wave.open(str(PROJECT/'development/sensevoice'/name)) as w:samples=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('float32')/32768
                    events={};text,elapsed=timed_transcribe(adapter,samples,16000)
                    report['rows'].append(dict(file=name,input_samples=len(samples),duration=len(samples)/16000,elapsed=elapsed,text=text,raw_text=adapter.raw_text,**events))
                    write_json(out/'progress.json',report)
    except Exception as exc:report['error']=repr(exc);raise
    finally:
        for h in handles:h.remove()
        if original is not None:
            model.llm.generate=original
            del original,model
        adapter.close();report['cuda_allocated_after_close']=torch.cuda.memory_allocated()
        if monitor:report.update(peak_mib=monitor.peak_mib,memory_measurement=monitor.measurement)
        write_json(out/'smoke.json',report)

if __name__=='__main__':main()
