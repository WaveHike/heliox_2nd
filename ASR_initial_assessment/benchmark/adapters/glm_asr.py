"""Pinned native Transformers GLM-ASR processor and conditional generation."""
import gc
from pathlib import Path
import numpy as np
from benchmark.adapters.base import ASRAdapter
from benchmark.adapters.firered import verify_files
from benchmark.timing import synchronize_device


class GLMASRAdapter(ASRAdapter):
    def load(self,cfg):
        import torch
        import transformers
        from transformers import AutoProcessor,GlmAsrForConditionalGeneration
        if getattr(self,'model',None) is not None:raise RuntimeError('already loaded')
        if cfg['requested_precision']!='bf16' or cfg['device']!='cuda:0' or cfg['batch_size']!=1 or cfg.get('quantization') or any(cfg.get(k) for k in ('vad_enabled','hotword_enabled','external_lm_enabled','timestamp_enabled')):raise ValueError('unsupported GLM protocol')
        if cfg['decoding']!={'do_sample':False,'num_beams':1,'max_new_tokens':500}:raise ValueError('unqualified decoding')
        if transformers.__version__!=cfg['transformers_version']:raise RuntimeError('pinned Transformers required')
        root=Path(cfg['local_model_path']);verify_files(root,cfg['asset_sha256'])
        self.processor=AutoProcessor.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
        self.model,info=GlmAsrForConditionalGeneration.from_pretrained(str(root),local_files_only=True,trust_remote_code=False,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa',output_loading_info=True)
        bad={k:v for k,v in info.items() if k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs') and v}
        if bad:raise RuntimeError('checkpoint loading mismatch: '+str(bad))
        self.model.eval();self.device=cfg['device'];self.dtype=torch.bfloat16;self.decoding=dict(cfg['decoding'])
        feature=self.processor.feature_extractor
        windows=int(self.processor.max_audio_len//feature.chunk_length)
        self.max_audio_samples=windows*feature.chunk_length*feature.sampling_rate
        if feature.sampling_rate!=16000:raise RuntimeError('native sample rate mismatch')
        params=list(self.model.parameters())
        if not all(p.dtype==self.dtype and p.device==torch.device(self.device) for p in params):raise RuntimeError('parameter precision/device mismatch')
        self.raw_text=None
        return dict(backend='transformers-glmasr',backend_version=transformers.__version__,precision='bf16',revision=cfg['revision'],parameter_dtype='torch.bfloat16',parameter_count=sum(p.numel() for p in params),checkpoint_load_mismatches=bad,attention_implementation=self.model.config._attn_implementation,decoding=self.decoding,native_prompt=self.processor.default_transcription_prompt,language_control='native recognition; no explicit language argument',chunk_seconds=feature.chunk_length,processor_max_audio_len=self.processor.max_audio_len,effective_window_limit_seconds=self.max_audio_samples/16000,generation_config=self.model.generation_config.to_dict())

    def transcribe(self,waveform,sample_rate):
        self.raw_text=None
        if sample_rate!=16000 or not isinstance(waveform,np.ndarray) or waveform.ndim!=1 or waveform.dtype!=np.float32 or not waveform.size or not np.isfinite(waveform).all():raise ValueError('expected complete mono 16k float32 audio')
        if waveform.size>self.max_audio_samples:raise ValueError('native processor would truncate this audio')
        inputs=self.processor.apply_transcription_request(waveform.copy(),sampling_rate=16000,return_tensors='pt')
        prompt_length=inputs.input_ids.shape[1]
        inputs=inputs.to(self.device,dtype=self.dtype)
        outputs=self.model.generate(**inputs,**self.decoding)
        decoded=self.processor.batch_decode(outputs[:,prompt_length:],skip_special_tokens=True)
        if len(decoded)!=1 or not isinstance(decoded[0],str):raise ValueError('expected one textual result')
        self.raw_text=decoded[0]
        return self.raw_text.strip()

    def synchronize(self):synchronize_device(self.device)

    def close(self):
        import torch
        model=getattr(self,'model',None)
        if model is not None:
            from accelerate.hooks import remove_hook_from_submodules
            remove_hook_from_submodules(model)
            model.to('cpu')
        self.model=None;self.processor=None;self.raw_text=None
        del model
        gc.collect()
        if torch.cuda.is_initialized():torch.cuda.empty_cache()
