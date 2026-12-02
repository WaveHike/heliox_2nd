"""Shared development Smoke with real native-window and generation observation."""
import json,wave
import numpy as np
import torch,yaml
from benchmark.adapters.glm_asr import GLMASRAdapter
from benchmark.runner import PROJECT,environment
from benchmark.gpu_monitor import GPUMonitor
from benchmark.result_io import write_json
from benchmark.timing import timed_transcribe


def main():
    reg=yaml.safe_load((PROJECT/'development/glm_candidate.yaml').read_text());cfg=dict(reg['defaults'],**reg['models']['glm_asr_nano_2512'])
    out=PROJECT/'results/glm_asr_nano_2512/smoke/bf16';out.mkdir(parents=True,exist_ok=False)
    report=dict(environment=environment('cuda:0'),rows=[],scope='Instrumented development Smoke only')
    adapter=GLMASRAdapter();handles=[];monitor=None;events={};original_generate=None;original_feature=None
    try:
        with torch.inference_mode():
            report['runtime']=adapter.load(cfg)
            original_generate=adapter.model.generate;original_feature=adapter.processor.feature_extractor
            class CaptureFeature:
                def __getattr__(self,name):return getattr(original_feature,name)
                def __call__(self,audio,**kw):
                    events['chunks']=[dict(samples=len(x),dtype=str(x.dtype)) for x in audio]
                    return original_feature(audio,**kw)
            adapter.processor.feature_extractor=CaptureFeature()
            def generate(**kw):
                value=original_generate(**kw);ids=value[:,kw['input_ids'].shape[1]:]
                tokens=ids.detach().cpu().tolist()[0];eos=adapter.model.generation_config.eos_token_id
                if isinstance(eos,int):eos=[eos]
                events['generation']=dict(tokens=len(tokens),token_ids=tokens,eos_reached=bool(tokens and tokens[-1] in eos),cap_reached=len(tokens)>=kw['max_new_tokens'],max_new_tokens=kw['max_new_tokens'],raw_decoded=adapter.processor.batch_decode(ids,skip_special_tokens=False)[0],feature_shape=list(kw['input_features'].shape),feature_dtype=str(kw['input_features'].dtype),valid_feature_lengths=kw['input_features_mask'].sum(-1).detach().cpu().tolist())
                return value
            adapter.model.generate=generate
            def encoder_hook(module,inputs,output):
                events['encoder']=dict(input_shape=list(inputs[0].shape),input_dtype=str(inputs[0].dtype),output_shape=list(output.last_hidden_state.shape),output_dtype=str(output.last_hidden_state.dtype))
            handles.append(adapter.model.audio_tower.register_forward_hook(encoder_hook))
            monitor=GPUMonitor(out/'gpu_memory.jsonl',report['environment']['gpu_uuid'])
            with monitor:
                for name in ['official_zh.wav','warmup/01.wav','warmup/03.wav','pilot/12.wav']:
                    with wave.open(str(PROJECT/'development/sensevoice'/name)) as w:samples=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('float32')/32768
                    events={};text,elapsed=timed_transcribe(adapter,samples,16000)
                    if sum(c['samples'] for c in events['chunks'])!=len(samples):raise RuntimeError('native processor omitted waveform samples')
                    report['rows'].append(dict(file=name,input_samples=len(samples),duration=len(samples)/16000,text=text,raw_text=adapter.raw_text,elapsed=elapsed,**events))
                    write_json(out/'progress.json',report)
    except Exception as e:report['error']=repr(e);raise
    finally:
        for h in handles:h.remove()
        if original_generate is not None:adapter.model.generate=original_generate
        if original_feature is not None:adapter.processor.feature_extractor=original_feature
        original_generate=None;original_feature=None
        adapter.close();report['cuda_allocated_after_close']=torch.cuda.memory_allocated()
        if monitor:report.update(peak_mib=monitor.peak_mib,memory_measurement=monitor.measurement)
        write_json(out/'smoke.json',report)

if __name__=='__main__':main()
