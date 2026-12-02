"""Four shared development WAVs with native encoder evidence."""
import json,wave
import numpy as np
import torch,yaml
from benchmark.adapters.firered import FireRedAdapter
from benchmark.runner import PROJECT,environment
from benchmark.gpu_monitor import GPUMonitor
from benchmark.result_io import write_json
from benchmark.timing import timed_transcribe


def main():
    reg=yaml.safe_load((PROJECT/'development/firered_candidate.yaml').read_text());cfg=dict(reg['defaults'],**reg['models']['fireredasr2_aed'])
    out=PROJECT/'results/fireredasr2_aed/smoke/fp32';out.mkdir(parents=True,exist_ok=False)
    report=dict(environment=environment('cuda:0'),rows=[]);a=FireRedAdapter();monitor=None;handle=None;enc=[]
    try:
        with torch.inference_mode():
            report['runtime']=a.load(cfg)
            def hook(module,inputs,outputs):
                enc.append(dict(frames=int(inputs[1][0]),padded_frames=inputs[0].shape[1],input_dtype=str(inputs[0].dtype),output_frames=int(outputs[1][0]),output_dtype=str(outputs[0].dtype)))
            handle=a.engine.model.encoder.register_forward_hook(hook)
            monitor=GPUMonitor(out/'gpu_memory.jsonl',report['environment']['gpu_uuid'])
            with monitor:
                for name in ['official_zh.wav','warmup/01.wav','warmup/03.wav','pilot/12.wav']:
                    with wave.open(str(PROJECT/'development/sensevoice'/name)) as w:samples=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('float32')/32768
                    enc.clear();text,elapsed=timed_transcribe(a,samples,16000)
                    report['rows'].append(dict(file=name,duration=len(samples)/16000,text=text,raw_text=a.raw_text,elapsed=elapsed,frontend=dict(a.last_diagnostics),encoder=list(enc)))
    except Exception as e:report['error']=repr(e);raise
    finally:
        if handle:handle.remove()
        a.close();report['cuda_allocated_after_close']=torch.cuda.memory_allocated()
        if monitor:report.update(peak_mib=monitor.peak_mib,memory_measurement=monitor.measurement)
        write_json(out/'smoke.json',report)

if __name__=='__main__':main()
