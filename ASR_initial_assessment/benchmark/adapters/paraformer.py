"""Plain offline Mandarin Paraformer-large using FunASR's local PyTorch path."""
import gc
import hashlib
from pathlib import Path

import numpy as np
import torch

from benchmark.adapters.base import ASRAdapter
from benchmark.timing import synchronize_device


AISHELL2 = "iic/speech_paraformer_asr_nat-zh-cn-16k-aishell2-vocab5212-pytorch"
AISHELL2_ASSETS = {"model.pb", "config.yaml", "configuration.json", "am.mvn", "decoding.yaml"}


CHECKPOINT = "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
ASSETS = {"model.pt", "config.yaml", "configuration.json", "tokens.json", "am.mvn", "seg_dict"}


class ParaformerAdapter(ASRAdapter):
    def load(self, cfg):
        from funasr import AutoModel

        if getattr(self, "engine", None) is not None:
            raise RuntimeError("adapter already loaded")
        if (cfg["checkpoint_id"] not in (CHECKPOINT, AISHELL2) or cfg["batch_size"] != 1 or cfg["device"] != "cuda:0"
                or cfg["language"] != "zh" or cfg["task"] != "transcribe" or cfg.get("quantization")
                or any(cfg[k] for k in ("vad_enabled", "punc_enabled", "hotword_enabled", "external_lm_enabled", "use_itn"))
                or cfg["decoding"] != {"decoding_ctc_weight": 0.0, "lm_weight": 0.0, "pred_timestamp": False}):
            raise ValueError("unsupported offline Paraformer protocol")
        aishell2 = cfg["checkpoint_id"] == AISHELL2
        root = Path(cfg["local_model_path"])
        assets = AISHELL2_ASSETS if aishell2 else ASSETS
        if root.name != cfg["revision"] or set(cfg["asset_sha256"]) != assets:
            raise ValueError("expected a pinned local Paraformer checkpoint")
        for name, expected in cfg["asset_sha256"].items():
            digest = hashlib.sha256()
            with (root / name).open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("checkpoint SHA-256 mismatch: " + name)
        self.device = cfg["device"]
        dtype = {"fp16": torch.float16, "fp32": torch.float32}[cfg["requested_precision"]]
        native = dict(model=str(root))
        if aishell2:
            native = aishell2_options(root)
        self.engine = AutoModel(**native, device=self.device, batch_size=1, disable_update=True,
                                trust_remote_code=False, ignore_init_mismatch=False, disable_pbar=True, fp16=dtype == torch.float16,
                                seed=42, **cfg["decoding"])
        model = self.engine.model.eval()
        if aishell2:
            state = torch.load(root / "model.pb", map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
        params = list(model.parameters())
        if type(model).__name__ != "Paraformer" or not all(
                p.dtype == dtype and p.device == torch.device(self.device) for p in params):
            raise RuntimeError("unexpected model, parameter precision or device")
        return dict(backend="funasr", precision=cfg["requested_precision"], parameter_dtype=str(dtype),
                    frontend_input="float32", revision=cfg["revision"], weight_bytes=(root / ("model.pb" if aishell2 else "model.pt")).stat().st_size,
                    parameter_count=sum(p.numel() for p in params))

    def transcribe(self, waveform, sample_rate):
        self.raw_text = None
        if (sample_rate != 16000 or not isinstance(waveform, np.ndarray) or waveform.ndim != 1
                or waveform.dtype != np.float32 or not waveform.size):
            raise ValueError("expected a complete mono 16 kHz float32 waveform")
        result = self.engine.generate(input=waveform, fs=16000, batch_size=1, cache={})
        if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], dict):
            raise ValueError("expected one FunASR transcription")
        raw = result[0].get("text")
        if not isinstance(raw, str):
            raise TypeError("FunASR transcription must contain text")
        self.raw_text = raw
        return raw.strip()

    def synchronize(self):
        synchronize_device(self.device)

    def close(self):
        self.engine = None
        self.raw_text = None
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def aishell2_options(root):
    """Translate the pinned legacy class names to the installed FunASR registry."""
    import yaml

    original = yaml.safe_load((root / "config.yaml").read_text())
    return dict(
        model="Paraformer", model_conf=original["model_conf"],
        encoder="ConformerEncoder", encoder_conf=original["encoder_conf"],
        decoder="ParaformerSANDecoder", decoder_conf=original["decoder_conf"],
        predictor="CifPredictor", predictor_conf=original["predictor_conf"],
        normalize="UtteranceMVN", normalize_conf=original["normalize_conf"],
        frontend="WavFrontend", frontend_conf=dict(original["frontend_conf"], cmvn_file=str(root / "am.mvn")),
        tokenizer="CharTokenizer", tokenizer_conf=dict(token_list=original["token_list"]),
        ctc_conf=original["ctc_conf"], sos=1, eos=2,
    )
