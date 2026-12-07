"""General waveform perturbations, independent of TTS and heliox simulation.

Speed perturbation uses resampling: duration and pitch both change.
The synthetic reverb is a control baseline, not a measured diving channel.
"""
import math
from typing import Tuple
import numpy as np
import soundfile as sf
from scipy import signal

def load_audio_mono(path: str) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return wav.astype(np.float32), int(sr)


def normalize_peak(wav: np.ndarray, peak: float = 0.98) -> np.ndarray:
    mx = float(np.max(np.abs(wav))) if wav.size > 0 else 0.0
    if mx <= 0.0:
        return wav.astype(np.float32)
    return (wav / mx * peak).astype(np.float32)


def speed_perturb(wav: np.ndarray, factor: float) -> np.ndarray:
    if factor <= 0:
        raise ValueError(f"Invalid speed factor: {factor}")
    # SciPy-only speed perturb to avoid librosa/numba runtime issues.
    new_len = max(1, int(round(len(wav) / float(factor))))
    out = signal.resample(wav, new_len)
    return out.astype(np.float32)


def add_white_noise_snr(wav: np.ndarray, snr_db: float) -> np.ndarray:
    sig_rms = math.sqrt(float(np.mean(np.square(wav))) + 1e-12)
    noise_rms = sig_rms / (10.0 ** (float(snr_db) / 20.0))
    noise = np.random.randn(len(wav)).astype(np.float32) * float(noise_rms)
    return (wav + noise).astype(np.float32)


def add_simple_reverb(wav: np.ndarray, sr: int, rt60_sec: float, mix: float) -> np.ndarray:
    # Construct a lightweight synthetic impulse response.
    ir_len = max(8, int(sr * max(0.03, rt60_sec)))
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.91 * t / max(rt60_sec, 1e-4)).astype(np.float32)
    ir = np.zeros(ir_len, dtype=np.float32)
    ir[0] = 1.0

    early = [(0.007, 0.55), (0.013, 0.35), (0.021, 0.25), (0.031, 0.15)]
    for dt, gain in early:
        idx = int(dt * sr)
        if 0 <= idx < ir_len:
            ir[idx] += float(gain)

    ir += (np.random.randn(ir_len).astype(np.float32) * 0.015) * decay
    ir *= decay
    wet = signal.fftconvolve(wav.astype(np.float32), ir, mode="full")[: len(wav)]
    out = (1.0 - mix) * wav + mix * wet.astype(np.float32)
    return out.astype(np.float32)


def resample_to_sr(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if int(src_sr) == int(dst_sr):
        return wav.astype(np.float32)
    new_len = max(1, int(round(len(wav) * float(dst_sr) / float(src_sr))))
    out = signal.resample(wav, new_len)
    return out.astype(np.float32)


