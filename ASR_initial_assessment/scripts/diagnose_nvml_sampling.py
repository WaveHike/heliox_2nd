"""Small CPU-load scheduling diagnosis; does not change measurement protocol."""
import json,time,sys
from pathlib import Path
import torch
from benchmark.gpu_monitor import GPUMonitor,_NVMLDevice
from benchmark.runner import PROJECT


def main():
    out=PROJECT/'development/qwen_nvml_diagnostic';out.mkdir(exist_ok=False)
    resident=torch.ones(1,device='cuda:0');torch.cuda.synchronize()
    report={}
    for label,interval in [('idle',0.005),('cpu_default',0.005),('cpu_gil_100ms',0.1)]:
        sys.setswitchinterval(interval)
        queries=[]
        original=_NVMLDevice.process_memory
        def query(self):
            start=time.perf_counter_ns();result=original(self);queries.append((time.perf_counter_ns()-start)/1e6);return result
        _NVMLDevice.process_memory=query
        try:
            with GPUMonitor(out/(label+'.jsonl'),'GPU-fea55bb1-feaa-78d1-276c-70aa239f16b7') as m:
                end=time.monotonic()+2
                while time.monotonic()<end:
                    if label=='idle': time.sleep(.01)
                    else: sum(i*i for i in range(10000))
            report[label]=dict(measurement=m.measurement,query_ms=queries)
        finally: _NVMLDevice.process_memory=original
    sys.setswitchinterval(.005)
    # Historical statistics only; no historical inference.
    for path in (PROJECT/'results/paraformer_zh/benchmark').glob('*/*/run_*/gpu_memory.jsonl'):
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        diffs=[(b['monotonic_ns']-a['monotonic_ns'])/1e6 for a,b in zip(rows,rows[1:])]
        report[str(path.relative_to(PROJECT))]=dict(interval_ms=diffs)
    (out/'report.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
