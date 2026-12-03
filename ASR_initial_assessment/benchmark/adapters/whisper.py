"""Pinned native OpenAI Whisper inference. Each call owns its decoding context."""
import gc
import hashlib
from pathlib import Path

import numpy as np
import torch

from benchmark.adapters.base import ASRAdapter
from benchmark.timing import synchronize_device


class WhisperAdapter(ASRAdapter):
    def load(self, cfg):
        import whisper

        if getattr(self, "engine", None) is not None:
            raise RuntimeError("adapter already loaded")
        if (cfg["device"] != "cuda:0" or cfg["requested_precision"] != "fp16"
                or cfg["batch_size"] != 1 or cfg["task"] != "transcribe" or cfg["language"] != "zh"
                or cfg["checkpoint_id"] not in {"openai/whisper-large-v3", "openai/whisper-small", "openai/whisper-large-v3-turbo",
                                                "openai/whisper-medium", "openai/whisper-base", "openai/whisper-tiny"} or cfg.get("quantization")
                or any(cfg[k] for k in ("hotword_enabled", "vad_enabled", "external_lm_enabled"))):
            raise ValueError("unsupported Whisper protocol")
        opts = cfg["decoding"]
        allowed = {"beam_size", "temperature", "condition_on_previous_text", "no_speech_threshold",
                   "compression_ratio_threshold", "logprob_threshold", "initial_prompt"}
        if (set(opts) != allowed or opts["initial_prompt"] is not None or opts["temperature"] != 0
                or opts["beam_size"] is not None):
            raise ValueError("expected deterministic greedy decoding without prompts")
        self.options = dict(opts, fp16=True, language=cfg["language"], task=cfg["task"], verbose=None)
        path = Path(cfg["local_model_path"])
        model_name = cfg["checkpoint_id"][len("openai/whisper-"):]
        expected = whisper._MODELS[model_name].split("/")[-2]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if not (digest.hexdigest() == cfg["revision"] == cfg["checkpoint_sha256"] == expected):
            raise ValueError("official Whisper checkpoint SHA-256 mismatch")
        self.device = cfg["device"]
        self.engine = whisper.load_model(str(path), device=self.device).eval()
        params = list(self.engine.parameters())
        if not all(p.device == torch.device(self.device) and p.dtype == torch.float32 for p in params):
            raise RuntimeError("unexpected native Whisper parameter dtype or device")
        return dict(backend="openai-whisper", backend_version=whisper.__version__, precision="fp16",
                    parameter_dtype="float32", frontend_input="float32", revision=expected,
                    parameter_count=sum(p.numel() for p in params), weight_bytes=path.stat().st_size,
                    decoding=self.options, window_seconds=30, n_mels=self.engine.dims.n_mels)

    def transcribe(self, waveform, sample_rate):
        self.raw_text = None
        if (sample_rate != 16000 or not isinstance(waveform, np.ndarray) or waveform.ndim != 1
                or waveform.dtype != np.float32 or not waveform.size):
            raise ValueError("expected a complete mono 16 kHz float32 waveform")
        result = self.engine.transcribe(waveform, **self.options)
        if not isinstance(result, dict) or not isinstance(result.get("text"), str):
            raise TypeError("Whisper result must contain text")
        self.raw_text = result["text"]
        self.segments = result["segments"]
        return self.raw_text.strip()

    def synchronize(self):
        synchronize_device(self.device)

    def close(self):
        self.engine = None
        self.raw_text = None
        self.segments = []
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
