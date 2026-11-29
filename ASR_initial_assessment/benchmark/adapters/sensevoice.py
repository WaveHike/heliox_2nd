"""SenseVoiceSmall using the local pretrained FunASR model and native frontend."""
import gc
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

from benchmark.adapters.base import ASRAdapter
from benchmark.timing import synchronize_device


def extract_text(result, control_tokens):
    if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], dict):
        raise ValueError("expected exactly one FunASR result")
    raw = result[0].get("text")
    if not isinstance(raw, str):
        raise TypeError("FunASR text must be a string")
    clean = re.sub(r"<\|[^<>|]+\|>", lambda m: "" if m[0] in control_tokens else m[0], raw)
    return raw, clean.strip()


class SenseVoiceAdapter(ASRAdapter):
    def load(self, cfg):
        from funasr import AutoModel
        if getattr(self, "engine", None) is not None:
            raise RuntimeError("adapter already loaded")
        if (cfg["batch_size"] != 1 or cfg["language"] != "zh" or cfg["use_itn"] is not True
                or any(cfg[k] for k in ("vad_enabled", "hotword_enabled", "external_lm_enabled"))
                or cfg.get("decoding") or cfg.get("quantization")):
            raise ValueError("unsupported SenseVoice protocol")
        self.device = cfg["device"]
        root = Path(cfg["local_model_path"])
        if self.device != "cuda:0" or not torch.cuda.is_available():
            raise RuntimeError("SenseVoice requires the selected CUDA GPU")
        if root.name != cfg["revision"] or not root.is_dir():
            raise ValueError("expected pinned local model directory")
        for name, expected in cfg["asset_sha256"].items():
            digest = hashlib.sha256()
            with (root / name).open("rb") as stream:
                for chunk in iter(lambda: stream.read(4 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("local checkpoint mismatch: " + name)
        self.controls = {s for s in json.loads((root / "tokens.json").read_text()) if s.startswith("<|") and s.endswith("|>")}
        precision = cfg["requested_precision"]
        dtype = {"fp16": torch.float16, "fp32": torch.float32}[precision]
        self.engine = AutoModel(model=str(root), device=self.device, disable_update=True, trust_remote_code=False,
                                disable_pbar=True, batch_size=1, fp16=precision == "fp16", seed=42)
        self.engine.model.eval()
        params = list(self.engine.model.parameters())
        if not all(p.device == torch.device(self.device) and p.dtype == dtype for p in params):
            raise RuntimeError("unexpected parameter precision/device")
        return dict(backend="funasr", precision=precision, parameter_count=sum(p.numel() for p in params),
                    weight_bytes=(root / "model.pt").stat().st_size, frontend_input="float32",
                    revision=cfg["revision"])

    def transcribe(self, waveform, sample_rate):
        self.raw_text = None
        if sample_rate != 16000 or not isinstance(waveform, np.ndarray) or waveform.ndim != 1 or waveform.dtype != np.float32:
            raise ValueError("expected a mono 16 kHz float32 waveform")
        result = self.engine.generate(input=waveform, fs=sample_rate, language="zh", use_itn=True,
                                      batch_size=1, cache={})
        self.raw_text, clean = extract_text(result, self.controls)
        return clean

    def synchronize(self):
        synchronize_device(self.device)

    def close(self):
        self.engine = None
        self.raw_text = None
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
