"""Pinned offline FP32 Sherpa-ONNX Zipformer transducer on CUDA."""
import gc
import hashlib
import importlib.metadata
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from benchmark.adapters.base import ASRAdapter
from benchmark.timing import synchronize_device

CHECKPOINT = 'k2-fsa/icefall-asr-zipformer-wenetspeech-small'
DECODING = dict(decoding_method='greedy_search', blank_penalty=0.0)
FILES = {name: 'exp/' + name + '-epoch-12-avg-2.onnx' for name in ('encoder', 'decoder', 'joiner')}
FILES['tokens'] = 'data/lang_char/tokens.txt'


class ZipformerAdapter(ASRAdapter):
    def load(self, cfg):
        if getattr(self, 'engine', None) is not None:
            raise RuntimeError('adapter already loaded')
        if (cfg['checkpoint_id'] != CHECKPOINT or cfg['device'] != 'cuda:0'
                or cfg['requested_precision'] != 'fp32' or cfg['batch_size'] != 1
                or cfg['language'] != 'zh' or cfg['task'] != 'transcribe'
                or cfg.get('quantization') or cfg['decoding'] != DECODING
                or cfg['provider'] != 'cuda' or cfg['num_threads'] != 8
                or any(cfg[k] for k in ('vad_enabled', 'punc_enabled', 'hotword_enabled', 'external_lm_enabled'))):
            raise ValueError('unsupported offline Zipformer protocol')
        root = Path(cfg['local_model_path'])
        if root.name != cfg['revision'] or set(cfg['asset_sha256']) != set(FILES.values()):
            raise ValueError('expected pinned Zipformer assets')
        for name, expected in cfg['asset_sha256'].items():
            if file_hash(root / name) != expected:
                raise ValueError('checkpoint SHA-256 mismatch: ' + name)
        import sherpa_onnx

        version = importlib.metadata.version('sherpa-onnx')
        if version != cfg['backend_version']:
            raise RuntimeError('unexpected Sherpa-ONNX build')
        library = Path(sherpa_onnx.__file__).parent / 'lib'
        for name, expected in cfg['runtime_sha256'].items():
            if file_hash(library / name) != expected:
                raise ValueError('runtime SHA-256 mismatch: ' + name)
        self.device = cfg['device']
        # Native runtime can log a CUDA initialization failure and silently use CPU.
        # Capture only construction messages, with normal inference logging unchanged.
        sys.stderr.flush()
        saved = os.dup(2)
        with tempfile.TemporaryFile(mode='w+b') as log:
            try:
                os.dup2(log.fileno(), 2)
                self.engine = sherpa_onnx.OfflineRecognizer.from_transducer(
                    **{key: str(root / value) for key, value in FILES.items()},
                    num_threads=8, sample_rate=16000, feature_dim=80, dither=0.0,
                    provider='cuda', debug=False, **DECODING)
            finally:
                os.dup2(saved, 2)
                os.close(saved)
                log.seek(0)
                messages = log.read().decode('utf8', errors='replace')
                sys.stderr.write(messages)
        if any(text in messages.lower() for text in ('fallback to cpu', 'failed to enable cuda', 'cuda provider is disabled')):
            self.engine = None
            raise RuntimeError('Sherpa CUDA initialization failed: ' + messages)
        return dict(backend='sherpa-onnx-cuda', backend_version=version, precision='fp32',
                    parameter_dtype='float32', revision=cfg['revision'], provider='cuda',
                    parameter_count=cfg['parameter_count'], parameter_count_basis=cfg['parameter_count_basis'],
                    weight_bytes=sum((root / value).stat().st_size for key, value in FILES.items() if key != 'tokens'),
                    decoding=DECODING, num_threads=8, sample_rate=16000, feature_dim=80,
                    dither=0.0, cuda_node_assignment_evidence=cfg['cuda_node_assignment_evidence'])

    def transcribe(self, waveform, sample_rate):
        self.raw_text = None
        if (sample_rate != 16000 or not isinstance(waveform, np.ndarray) or waveform.ndim != 1
                or waveform.dtype != np.float32 or not waveform.size):
            raise ValueError('expected a complete mono 16 kHz float32 waveform')
        stream = self.engine.create_stream()
        self.input_samples = len(waveform)
        stream.accept_waveform(sample_rate, waveform)
        self.engine.decode_stream(stream)
        result = stream.result
        self.raw_text = result.text
        self.timestamps = result.timestamps
        if not isinstance(self.raw_text, str):
            raise TypeError('Sherpa result must contain text')
        return self.raw_text.strip()

    def synchronize(self):
        synchronize_device(self.device)

    def close(self):
        self.engine = None
        self.raw_text = None
        gc.collect()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()
