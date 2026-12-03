"""Pinned native WeNet U2++ Conformer with full-context attention rescoring."""
import gc
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from benchmark.adapters.base import ASRAdapter
from benchmark.timing import synchronize_device

CHECKPOINT = 'wenetspeech_u2pp_conformer_exp.tar.gz'
DECODING = dict(beam_size=10, decoding_chunk_size=-1, num_decoding_left_chunks=-1,
                ctc_weight=0.5, reverse_weight=0.0, simulate_streaming=False)
ASSETS = {'final.pt', 'train.yaml', 'global_cmvn', 'units.txt'}


class WeNetAdapter(ASRAdapter):
    def load(self, cfg):
        if getattr(self, 'engine', None) is not None:
            raise RuntimeError('adapter already loaded')
        if (cfg['checkpoint_id'] != CHECKPOINT or cfg['device'] != 'cuda:0'
                or cfg['requested_precision'] != 'fp32' or cfg['batch_size'] != 1
                or cfg['language'] != 'zh' or cfg['task'] != 'transcribe'
                or cfg.get('quantization') or cfg['decoding'] != DECODING
                or any(cfg[k] for k in ('vad_enabled', 'punc_enabled', 'hotword_enabled', 'external_lm_enabled'))):
            raise ValueError('unsupported WeNet protocol')
        root = Path(cfg['local_model_path'])
        source = Path(cfg['source_path'])
        if root.name != cfg['revision'] or set(cfg['asset_sha256']) != ASSETS:
            raise ValueError('expected pinned WeNet assets')
        for folder, hashes in [(root, cfg['asset_sha256']), (source, cfg['source_sha256'])]:
            for name, expected in hashes.items():
                digest = hashlib.sha256()
                with (folder / name).open('rb') as stream:
                    for chunk in iter(lambda: stream.read(8 << 20), b''):
                        digest.update(chunk)
                if digest.hexdigest() != expected:
                    raise ValueError('checkpoint/source SHA-256 mismatch: ' + name)
        sys.path.insert(0, str(source))
        from wenet.transformer.asr_model import init_asr_model

        config = yaml.safe_load((root / 'train.yaml').read_text())
        config['cmvn_file'] = str(root / 'global_cmvn')
        self.engine = init_asr_model(config)
        state = torch.load(root / 'final.pt', map_location='cpu', weights_only=True)
        self.engine.load_state_dict(state, strict=True)
        self.device = cfg['device']
        self.engine = self.engine.to(self.device).eval()
        parameters = list(self.engine.parameters())
        if not all(p.dtype == torch.float32 and p.device == torch.device(self.device) for p in parameters):
            raise RuntimeError('unexpected WeNet device or dtype')
        self.tokens = {}
        for line in (root / 'units.txt').read_text().splitlines():
            token, index = line.rsplit(maxsplit=1)
            self.tokens[int(index)] = token
        if set(self.tokens) != set(range(config['output_dim'])):
            raise ValueError('inconsistent WeNet vocabulary')
        self.options = dict(cfg['decoding'])
        self.fbank_options = dict(config['dataset_conf']['fbank_conf'], dither=0.0)
        return dict(backend='wenet-native', backend_version=cfg['source_revision'], precision='fp32',
                    parameter_dtype='torch.float32', revision=cfg['revision'],
                    parameter_count=sum(p.numel() for p in parameters),
                    weight_bytes=(root / 'final.pt').stat().st_size, decoding=self.options,
                    frontend=self.fbank_options, cmvn='checkpoint global_cmvn', strict_load=True)

    def transcribe(self, waveform, sample_rate):
        self.raw_text = None
        if (sample_rate != 16000 or not isinstance(waveform, np.ndarray) or waveform.ndim != 1
                or waveform.dtype != np.float32 or not waveform.size):
            raise ValueError('expected a complete mono 16 kHz float32 waveform')
        from torchaudio.compliance.kaldi import fbank

        # Match the pinned native processor and recognize.py, including PCM scale and test dither.
        features = fbank(torch.from_numpy(waveform).unsqueeze(0) * (1 << 15),
                         sample_frequency=16000, energy_floor=0.0, **self.fbank_options)
        self.input_samples = len(waveform)
        self.feature_frames = len(features)
        features = features.unsqueeze(0).to(self.device)
        lengths = torch.tensor([self.feature_frames], device=self.device)
        hypothesis, _ = self.engine.attention_rescoring(features, lengths, **self.options)
        content = []
        for token in hypothesis:
            if token == self.engine.eos:
                break
            content.append(self.tokens[token])
        self.raw_text = ''.join(content)
        return self.raw_text.strip()

    def synchronize(self):
        synchronize_device(self.device)

    def close(self):
        self.engine = None
        self.raw_text = None
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
