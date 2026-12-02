"""Pinned official Fun-ASR-Nano text-only inference, optional dependencies."""
import gc
import hashlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
from benchmark.adapters.base import ASRAdapter
from benchmark.adapters.firered import verify_files
from benchmark.timing import synchronize_device


def audit_loaded_parameters(model, loaded_keys):
    groups={}
    for name,param in model.named_parameters(remove_duplicate=False):
        groups.setdefault(id(param),[]).append(name)
    missing=[names for names in groups.values() if not set(names).intersection(loaded_keys)]
    if missing:raise RuntimeError('uninitialized parameter groups: '+str(missing[:8]))
    return dict(unique_parameter_groups=len(groups),loaded_keys=len(loaded_keys),missing_parameter_groups=0)


class FunNanoAdapter(ASRAdapter):
    def load(self,cfg):
        import torch
        from funasr import AutoModel
        if getattr(self,'engine',None) is not None:raise RuntimeError('already loaded')
        if cfg['requested_precision']!='fp32' or cfg['device']!='cuda:0' or cfg['batch_size']!=1 or cfg.get('quantization') or any(cfg.get(k) for k in ('vad_enabled','hotword_enabled','external_lm_enabled','timestamp_enabled')):
            raise ValueError('unsupported Nano protocol')
        if cfg['decoding']!={'do_sample':False,'num_beams':1,'max_new_tokens':512}:raise ValueError('unqualified decoder configuration')
        root=Path(cfg['local_model_path']);source=Path(cfg['source_path'])
        verify_files(root,cfg['asset_sha256']);verify_files(source,cfg['source_sha256'])
        sys.path.insert(0,str(source))
        spec=importlib.util.spec_from_file_location('heliox_fun_nano_pinned',source/'model.py')
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        cls=module.FunASRNano
        original=cls.on_pretrained_model_loaded
        def audited(model,keys):
            original(model,keys)
            model._benchmark_load_audit=audit_loaded_parameters(model,keys)
        cls.on_pretrained_model_loaded=audited
        try:
            self.engine,self.options=cls.from_pretrained(model=str(root),hub='hf',device=cfg['device'],
                remote_code=str(source/'model.py'),disable_update=True,ctc_decoder=None,
                ignore_init_mismatch=False,ncpu=cfg['cpu_threads'],seed=42,
                tokenizer_conf={'init_param_path':str(root/'Qwen3-0.6B')},
                llm_conf={'init_param_path':str(root/'Qwen3-0.6B')})
        finally:cls.on_pretrained_model_loaded=original
        if not hasattr(self.engine,'_benchmark_load_audit'):raise RuntimeError('checkpoint audit hook did not run')
        if self.engine.ctc_decoder is not None or getattr(self.engine,'ctc',None) is not None:raise RuntimeError('timestamp branch enabled')
        self.engine=self.engine.eval().float()
        self.device=cfg['device']
        if self.options['frontend'].fs!=16000:raise RuntimeError('native frontend sample rate mismatch')
        self.options.update(device=self.device,language='中文',itn=cfg['itn'],hotwords=[],batch_size=1,
                            max_length=512,llm_dtype='fp32',llm_kwargs={'do_sample':False,'num_beams':1},
                            teacherforcing=False)
        params=list(self.engine.parameters())
        if not all(p.dtype==torch.float32 and p.device==torch.device(self.device) for p in params):raise RuntimeError('precision/device mismatch')
        self.raw_text=None
        return dict(backend='funasr-nano-native',precision='fp32',revision=cfg['revision'],
            source_revision=cfg['source_revision'],parameter_dtype='torch.float32',parameter_count=sum(p.numel() for p in params),
            checkpoint_audit=self.engine._benchmark_load_audit,ctc_alignment_enabled=False,
            native_prompt=self.engine.get_prompt([],language='中文',itn=cfg['itn']),
            decoding=cfg['decoding'],itn=cfg['itn'],cpu_threads=torch.get_num_threads(),
            generation_config=self.engine.llm.generation_config.to_dict(),
            tf32_flags=dict(matmul=torch.backends.cuda.matmul.allow_tf32,cudnn=torch.backends.cudnn.allow_tf32))

    def transcribe(self,waveform,sample_rate):
        import torch
        self.raw_text=None
        if sample_rate!=16000 or not isinstance(waveform,np.ndarray) or waveform.ndim!=1 or waveform.dtype!=np.float32 or not waveform.size or not np.isfinite(waveform).all():raise ValueError('expected complete mono 16k float32 audio')
        if self.options.get('prev_text'):raise ValueError('cross-item text context is forbidden')
        native_options={k:v for k,v in self.options.items() if k not in {'fs','prev_text'}}
        result,meta=self.engine.inference(data_in=[torch.from_numpy(waveform.copy())],key=['benchmark'],**native_options)
        if not isinstance(result,list) or len(result)!=1 or not isinstance(result[0],dict):raise ValueError('expected exactly one native result')
        text=result[0].get('text')
        if not isinstance(text,str):raise TypeError('native text must be a string')
        self.raw_text=text
        return text.strip()

    def synchronize(self):synchronize_device(self.device)

    def close(self):
        import torch
        self.engine=None;self.options={};self.raw_text=None
        gc.collect()
        if torch.cuda.is_initialized():torch.cuda.empty_cache()
