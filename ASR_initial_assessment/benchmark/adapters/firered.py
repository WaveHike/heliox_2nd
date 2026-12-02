"""Pinned official FireRedASR2 AED components, with native errors propagated."""
import gc
import hashlib
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import numpy as np
from benchmark.adapters.base import ASRAdapter
from benchmark.timing import synchronize_device


def verify_files(root, hashes):
    if not hashes:raise ValueError('pinned SHA-256 inventory required')
    for name,expected in hashes.items():
        h=hashlib.sha256()
        with (root/name).open('rb') as f:
            for block in iter(lambda:f.read(8<<20),b''):h.update(block)
        if h.hexdigest()!=expected:raise ValueError('SHA-256 mismatch: '+name)


class FireRedAdapter(ASRAdapter):
    def load(self,cfg):
        import torch
        if getattr(self,'engine',None) is not None:raise RuntimeError('already loaded')
        if cfg['requested_precision']!='fp32' or cfg['device']!='cuda:0' or cfg['batch_size']!=1 or cfg.get('quantization') or any(cfg.get(k) for k in ('vad_enabled','hotword_enabled','external_lm_enabled','punc_enabled')):
            raise ValueError('unsupported FireRed protocol')
        required={'beam_size','nbest','decode_max_len','softmax_smoothing','length_penalty','eos_penalty'}
        if set(cfg['decoding'])!=required or cfg['decoding']['nbest']!=1:raise ValueError('invalid decoding')
        root=Path(cfg['local_model_path']);source=Path(cfg['source_path'])
        verify_files(root,cfg['asset_sha256']);verify_files(source,cfg['source_sha256'])
        sys.path.insert(0,str(source))
        from fireredasr2s.fireredasr2.data.asr_feat import ASRFeatExtractor
        from fireredasr2s.fireredasr2.models.fireredasr_aed import FireRedAsrAed
        from fireredasr2s.fireredasr2.tokenizer.aed_tokenizer import ChineseCharEnglishSpmTokenizer
        package=torch.load(root/'model.pth.tar',map_location='cpu',weights_only=False)
        model=FireRedAsrAed.from_args(package['args'])
        model.load_state_dict(package['model_state_dict'],strict=True)
        del package
        self.device=cfg['device'];self.decoding=dict(cfg['decoding'])
        model=model.eval().float().to(self.device)
        self.engine=SimpleNamespace(model=model,feat_extractor=ASRFeatExtractor(str(root/'cmvn.ark')),tokenizer=ChineseCharEnglishSpmTokenizer(str(root/'dict.txt'),str(root/'train_bpe1000.model')))
        params=list(model.parameters())
        if not all(p.dtype==torch.float32 and p.device==torch.device(self.device) for p in params):raise RuntimeError('parameter dtype/device mismatch')
        self.raw_text=None
        return dict(backend='fireredasr2-aed-native',precision='fp32',revision=cfg['revision'],source_revision=cfg['source_revision'],parameter_count=sum(p.numel() for p in params),parameter_dtype='torch.float32',feature_dtype='torch.float32',decoding=self.decoding,waveform_amplitude='native PCM16 scale, float32',external_lm=False,vad=False,punctuation=False,checkpoint_load_strict=True)

    def transcribe(self,waveform,sample_rate):
        import torch
        if sample_rate!=16000 or not isinstance(waveform,np.ndarray) or waveform.ndim!=1 or waveform.dtype!=np.float32 or not waveform.size or not np.isfinite(waveform).all():raise ValueError('expected complete mono 16k float32 audio')
        self.raw_text=None
        feats,lengths,durs,paths,ids=self.engine.feat_extractor([[16000,waveform*32768.0]],['benchmark'])
        expected=1+(len(waveform)-400)//160
        if feats is None or len(lengths)!=1 or lengths[0].item()!=expected:raise RuntimeError('native frontend omitted or truncated audio')
        self.last_diagnostics=dict(input_samples=len(waveform),feature_frames=int(lengths[0]),expected_feature_frames=expected)
        hyps=self.engine.model.transcribe(feats.to(self.device,dtype=torch.float32),lengths.to(self.device),**self.decoding,return_timestamp=False,elm=None,elm_weight=0.0)
        if len(hyps)!=1 or len(hyps[0])!=1:raise RuntimeError('missing native hypothesis')
        tokens=hyps[0][0]['yseq'].detach().cpu().tolist()
        self.last_diagnostics['output_tokens']=len(tokens)
        self.raw_text=self.engine.tokenizer.detokenize(tokens)
        if not isinstance(self.raw_text,str):raise TypeError('expected textual hypothesis')
        return re.sub(r'(<blank>)|(<sil>)','',self.raw_text).lower().strip()

    def synchronize(self):synchronize_device(self.device)

    def close(self):
        import torch
        self.engine=None;self.raw_text=None
        gc.collect()
        if torch.cuda.is_initialized():torch.cuda.empty_cache()
