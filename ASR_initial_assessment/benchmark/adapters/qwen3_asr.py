"""Pinned official Qwen3 ASR Transformers backend (optional dependency)."""
import gc
import hashlib
from pathlib import Path
import numpy as np
from benchmark.adapters.base import ASRAdapter
from benchmark.timing import synchronize_device


class Qwen3ASRAdapter(ASRAdapter):
    def load(self, cfg):
        import torch
        from qwen_asr import Qwen3ASRModel
        if getattr(self, 'engine', None) is not None:
            raise RuntimeError('adapter already loaded')
        if (cfg['requested_precision'] != 'bf16' or cfg['device'] != 'cuda:0'
                or cfg['batch_size'] != 1 or cfg['language'] != 'zh' or cfg['task'] != 'transcribe'
                or cfg.get('quantization') or any(cfg.get(k) for k in
                ('hotword_enabled','vad_enabled','external_lm_enabled','forced_aligner'))):
            raise ValueError('unsupported Qwen protocol')
        opts = cfg['decoding']
        if set(opts) != {'do_sample','max_new_tokens','max_inference_batch_size','num_beams'} or opts['do_sample'] is not False or opts['num_beams'] != 1 or opts['max_inference_batch_size'] != 1 or not isinstance(opts['max_new_tokens'],int) or opts['max_new_tokens'] < 1:
            raise ValueError('expected deterministic batch-one decoding without context')
        path = Path(cfg['local_model_path'])
        if not cfg.get('asset_sha256'):
            raise ValueError('complete asset SHA-256 list required')
        for name, expected in cfg['asset_sha256'].items():
            digest = hashlib.sha256()
            with (path / name).open('rb') as stream:
                for chunk in iter(lambda: stream.read(8<<20),b''): digest.update(chunk)
            if digest.hexdigest() != expected: raise ValueError('asset SHA-256 mismatch: '+name)
        self.device = cfg['device']
        self.engine = Qwen3ASRModel.from_pretrained(str(path),dtype=torch.bfloat16,
            device_map=self.device,local_files_only=True,attn_implementation='sdpa',
            forced_aligner=None,max_inference_batch_size=1,max_new_tokens=opts['max_new_tokens'])
        model = self.engine.model.eval()
        model.generation_config.do_sample = False
        model.generation_config.num_beams = 1
        params = list(model.parameters())
        if not all(p.dtype == torch.bfloat16 and p.device == torch.device(self.device) for p in params):
            raise RuntimeError('unexpected Qwen parameter dtype/device')
        self.raw_text = None
        return dict(backend='qwen-asr-transformers',precision='bf16',revision=cfg['revision'],
            parameter_dtype='torch.bfloat16',parameter_count=sum(p.numel() for p in params),
            attention_implementation=model.config._attn_implementation,
            generation_config=model.generation_config.to_dict(),decoding=opts,
            frontend_input='float32',max_asr_input_seconds=1200)

    def transcribe(self, waveform, sample_rate):
        self.raw_text = None
        if sample_rate != 16000 or not isinstance(waveform,np.ndarray) or waveform.ndim != 1 or waveform.dtype != np.float32 or not waveform.size or not np.isfinite(waveform).all():
            raise ValueError('expected complete mono 16 kHz float32 waveform')
        result = self.engine.transcribe(audio=(waveform.copy(),16000),language='Chinese',context='',return_time_stamps=False)
        if len(result) != 1 or not isinstance(result[0].text,str): raise TypeError('expected one textual result')
        self.raw_text = result[0].text
        return self.raw_text.strip()

    def synchronize(self):
        synchronize_device(self.device)

    def close(self):
        import torch
        engine = getattr(self, "engine", None)
        if engine is not None:
            from accelerate.hooks import remove_hook_from_submodules
            remove_hook_from_submodules(engine.model)
            engine.model.to("cpu")
        self.engine = None
        del engine
        self.raw_text = None
        gc.collect()
        if torch.cuda.is_initialized(): torch.cuda.empty_cache()
