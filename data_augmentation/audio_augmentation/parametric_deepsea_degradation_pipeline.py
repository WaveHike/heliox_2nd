#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
参数化深海退化语料生成脚本（保留已有扩增文本）

核心目标：
1) 保留已有文本扩增结果（augmented_texts.jsonl）；
2) 用 CosyVoice 先生成常压中文语音（ordinary）；
3) 用“参数化深海退化生成器”将 ordinary 映射为深海/氦氧退化语音（deepsea）：
   - 共振峰非线性偏移（保 F0，不做时轴拉伸）；
   - 真实样本驱动的非平稳噪声模型（背景 + 突发阀门/气泡）。
4) 输出平行监督清单 manifest_parametric_deepsea.jsonl。

说明：
- 本脚本侧重工程可运行与可控参数，便于后续做 depth/SNR 消融。
- 退化模型是“参数化近似 + 真实噪声统计驱动”，不是端到端物理仿真器。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import numpy as np
import soundfile as sf
from scipy import signal



def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_name(text: str, max_len: int = 64) -> str:
    t = re.sub(r"\s+", "", str(text).strip())
    t = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", t).strip("_")
    if not t:
        t = "utt"
    return t[:max_len]


def load_audio_mono(path: str, target_sr: int) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if int(sr) != int(target_sr):
        # 用 scipy 做重采样，避免对 librosa 的硬依赖。
        new_len = max(1, int(round(len(wav) * float(target_sr) / float(sr))))
        wav = signal.resample(wav, new_len).astype(np.float32)
    mx = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if mx > 0:
        wav = wav / mx
    return wav


def write_audio(path: str, wav: np.ndarray, sr: int) -> None:
    ensure_dir(Path(path).parent)
    sf.write(path, wav.astype(np.float32), sr)


def parse_float_list(s: str) -> List[float]:
    if not s.strip():
        return []
    out: List[float] = []
    for x in s.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(float(x))
    return out


def contiguous_regions(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return [start, end) frame indices for True regions."""
    if mask.size == 0:
        return []
    m = mask.astype(np.int32)
    dm = np.diff(m, prepend=0, append=0)
    starts = np.where(dm == 1)[0]
    ends = np.where(dm == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e > s]


@dataclass
class DegradationConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    env_smooth_bins: int = 23
    depth_min_m: float = 12.0
    depth_max_m: float = 130.0
    base_formant_shift: float = 1.10
    max_formant_shift: float = 1.88
    nonlinear_warp_alpha_base: float = 0.08
    nonlinear_warp_alpha_max: float = 0.55
    nonlinear_warp_beta_base: float = 1.4
    nonlinear_warp_beta_max: float = 2.8
    hf_tilt_db_per_oct_base: float = -4.0
    hf_tilt_db_per_oct_max: float = 4.0
    normalize_peak: float = 0.98


class ParametricDeepSeaDegrader:
    """共振峰非线性偏移退化器（保 F0）。"""

    def __init__(self, cfg: DegradationConfig):
        self.cfg = cfg

    def depth_norm(self, depth_m: float) -> float:
        d0 = float(self.cfg.depth_min_m)
        d1 = float(self.cfg.depth_max_m)
        if d1 <= d0:
            return 0.5
        x = (float(depth_m) - d0) / (d1 - d0)
        return float(np.clip(x, 0.0, 1.0))

    def map_params(self, depth_m: float) -> Dict[str, float]:
        x = self.depth_norm(depth_m)
        # 深度越大，formant shift 与高频抬升越强；映射非线性增强。
        formant_ratio = self.cfg.base_formant_shift + (
            self.cfg.max_formant_shift - self.cfg.base_formant_shift
        ) * (x ** 1.28)
        warp_alpha = self.cfg.nonlinear_warp_alpha_base + (
            self.cfg.nonlinear_warp_alpha_max - self.cfg.nonlinear_warp_alpha_base
        ) * (x ** 1.15)
        warp_beta = self.cfg.nonlinear_warp_beta_base + (
            self.cfg.nonlinear_warp_beta_max - self.cfg.nonlinear_warp_beta_base
        ) * x
        hf_tilt = self.cfg.hf_tilt_db_per_oct_base + (
            self.cfg.hf_tilt_db_per_oct_max - self.cfg.hf_tilt_db_per_oct_base
        ) * (x ** 1.20)
        return {
            "depth_m": float(depth_m),
            "depth_norm": x,
            "formant_shift_ratio": float(formant_ratio),
            "warp_alpha": float(warp_alpha),
            "warp_beta": float(warp_beta),
            "hf_tilt_db_per_oct": float(hf_tilt),
        }

    @staticmethod
    def _smooth_envelope(mag: np.ndarray, smooth_bins: int) -> np.ndarray:
        kernel = np.ones(max(3, int(smooth_bins)), dtype=np.float32)
        kernel = kernel / float(kernel.sum())
        env = np.stack([np.convolve(frame, kernel, mode="same") for frame in mag.T], axis=1)
        return np.maximum(env, 1e-8)

    @staticmethod
    def _interp_warp_env(env: np.ndarray, src_idx: np.ndarray) -> np.ndarray:
        f_bins, t_bins = env.shape
        x = np.arange(f_bins, dtype=np.float32)
        out = np.zeros_like(env)
        for t in range(t_bins):
            out[:, t] = np.interp(
                src_idx,
                x,
                env[:, t],
                left=float(env[0, t]),
                right=float(env[-1, t]),
            )
        return np.maximum(out, 1e-8)

    @staticmethod
    def _apply_hf_tilt(mag: np.ndarray, sr: int, tilt_db_per_oct: float) -> np.ndarray:
        freqs = np.linspace(1.0, sr * 0.5, mag.shape[0], dtype=np.float32)
        gain_db = tilt_db_per_oct * np.log2(freqs / 500.0)
        gain_db = np.clip(gain_db, -18.0, 12.0)
        gain = (10.0 ** (gain_db / 20.0)).astype(np.float32)
        return mag * gain[:, None]

    def degrade_speech(self, wav: np.ndarray, depth_m: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        仅对谱包络做非线性上移，保留细结构和时轴 => 基频/韵律基本保持。
        """
        p = self.map_params(depth_m)
        cfg = self.cfg

        freqs, _, zxx = signal.stft(
            wav,
            fs=cfg.sample_rate,
            nperseg=cfg.win_length,
            noverlap=cfg.win_length - cfg.hop_length,
            nfft=cfg.n_fft,
            window="hann",
            boundary=None,
            padded=False,
        )
        if zxx.size == 0:
            return wav.astype(np.float32), {"speech_degradation": p, "note": "empty_stft"}

        mag = np.abs(zxx).astype(np.float32)
        pha = np.angle(zxx).astype(np.float32)

        env = self._smooth_envelope(mag, cfg.env_smooth_bins)
        fine = mag / np.maximum(env, 1e-8)

        f_bins = env.shape[0]
        x = np.arange(f_bins, dtype=np.float32)
        x_norm = x / max(1.0, float(f_bins - 1))
        # 非线性频率映射：高频提升更明显，低频相对保守。
        # src = target / (global_shift * (1 + alpha * target^beta))
        local_scale = p["formant_shift_ratio"] * (1.0 + p["warp_alpha"] * (x_norm ** p["warp_beta"]))
        src_idx = x / np.maximum(local_scale, 1e-6)
        src_idx = np.clip(src_idx, 0.0, float(f_bins - 1))
        warped_env = self._interp_warp_env(env, src_idx)

        new_mag = warped_env * fine
        new_mag = self._apply_hf_tilt(new_mag, cfg.sample_rate, p["hf_tilt_db_per_oct"])
        zxx2 = new_mag * np.exp(1j * pha)

        _, y = signal.istft(
            zxx2,
            fs=cfg.sample_rate,
            nperseg=cfg.win_length,
            noverlap=cfg.win_length - cfg.hop_length,
            nfft=cfg.n_fft,
            window="hann",
            input_onesided=True,
            boundary=None,
        )
        if len(y) > len(wav):
            y = y[: len(wav)]
        elif len(y) < len(wav):
            y = np.pad(y, (0, len(wav) - len(y)))
        y = y.astype(np.float32)

        mx = float(np.max(np.abs(y))) if len(y) else 0.0
        if mx > 0:
            y = y / mx * float(cfg.normalize_peak)

        meta = {
            "speech_degradation": p,
            "f0_preserve_assumption": "No time-scale modification; envelope warping only",
        }
        return y, meta


@dataclass
class NoiseModelConfig:
    sample_rate: int = 22050
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    low_energy_quantile: float = 0.22
    flux_quantile: float = 0.90
    min_bg_seg_ms: float = 80.0
    max_bg_seg_ms: float = 1400.0
    min_burst_ms: float = 35.0
    max_burst_ms: float = 260.0
    max_noise_files: int = 500
    max_bg_clips: int = 5000
    max_burst_clips: int = 4000
    background_gain: float = 1.0
    burst_gain: float = 1.0
    burst_rate_hz_base: float = 0.8
    burst_rate_hz_max: float = 8.0


class NonstationaryNoiseModel:
    """从真实深海样本提取非平稳噪声片段：背景噪声 + 突发噪声。"""

    def __init__(self, cfg: NoiseModelConfig):
        self.cfg = cfg
        self.bg_clips: List[np.ndarray] = []
        self.burst_clips: List[np.ndarray] = []

    def _extract_energy(self, wav: np.ndarray) -> Tuple[np.ndarray, int, int]:
        fl = max(64, int(round(self.cfg.frame_ms / 1000.0 * self.cfg.sample_rate)))
        hp = max(32, int(round(self.cfg.hop_ms / 1000.0 * self.cfg.sample_rate)))
        if len(wav) < fl:
            return np.array([], dtype=np.float32), fl, hp
        n = 1 + (len(wav) - fl) // hp
        e = np.empty((n,), dtype=np.float32)
        for i in range(n):
            s = i * hp
            x = wav[s : s + fl]
            e[i] = float(np.sqrt(np.mean(x * x) + 1e-12))
        return e, fl, hp

    def _extract_flux(self, wav: np.ndarray) -> np.ndarray:
        _, _, z = signal.stft(
            wav,
            fs=self.cfg.sample_rate,
            nperseg=512,
            noverlap=352,
            nfft=512,
            window="hann",
            boundary=None,
            padded=False,
        )
        if z.size == 0:
            return np.array([], dtype=np.float32)
        mag = np.abs(z).astype(np.float32)
        d = np.diff(mag, axis=1)
        flux = np.mean(np.maximum(d, 0.0), axis=0)
        if flux.size:
            flux = np.concatenate([[flux[0]], flux], axis=0)
        return flux.astype(np.float32)

    def _append_clip_limited(self, bank: List[np.ndarray], clip: np.ndarray, max_num: int) -> None:
        if len(bank) >= max_num:
            return
        if clip.size == 0:
            return
        mx = float(np.max(np.abs(clip)))
        if mx > 0:
            clip = (clip / mx).astype(np.float32)
        bank.append(clip.astype(np.float32))

    def fit(self, noise_audio_paths: Sequence[str]) -> Dict[str, Any]:
        paths = list(noise_audio_paths)
        random.shuffle(paths)
        paths = paths[: int(self.cfg.max_noise_files)]

        min_bg = int(round(self.cfg.min_bg_seg_ms / 1000.0 * self.cfg.sample_rate))
        max_bg = int(round(self.cfg.max_bg_seg_ms / 1000.0 * self.cfg.sample_rate))
        min_burst = int(round(self.cfg.min_burst_ms / 1000.0 * self.cfg.sample_rate))
        max_burst = int(round(self.cfg.max_burst_ms / 1000.0 * self.cfg.sample_rate))

        ok_files = 0
        for p in paths:
            try:
                wav = load_audio_mono(p, self.cfg.sample_rate)
            except Exception:
                continue
            if len(wav) < 512:
                continue
            ok_files += 1

            # 1) 低能量片段 -> 背景噪声候选
            e, fl, hp = self._extract_energy(wav)
            if e.size > 0:
                thr = float(np.quantile(e, self.cfg.low_energy_quantile))
                low_mask = e <= thr
                for s_f, e_f in contiguous_regions(low_mask):
                    s = s_f * hp
                    t = e_f * hp + fl
                    seg = wav[s:t]
                    if len(seg) < min_bg:
                        continue
                    if len(seg) > max_bg:
                        seg = seg[:max_bg]
                    self._append_clip_limited(self.bg_clips, seg, self.cfg.max_bg_clips)

            # 2) 高频谱通量突发 -> 阀门/气泡突发候选
            flux = self._extract_flux(wav)
            if flux.size > 0:
                f_thr = float(np.quantile(flux, self.cfg.flux_quantile))
                idx = np.where(flux >= f_thr)[0]
                hop = 160  # 与 _extract_flux 的 STFT hop 对应
                for j in idx:
                    c = int(j * hop)
                    left = max(0, c - int(0.03 * self.cfg.sample_rate))
                    right = min(len(wav), c + int(0.18 * self.cfg.sample_rate))
                    seg = wav[left:right]
                    if len(seg) < min_burst:
                        continue
                    if len(seg) > max_burst:
                        seg = seg[:max_burst]
                    self._append_clip_limited(self.burst_clips, seg, self.cfg.max_burst_clips)

        return {
            "num_input_paths": len(paths),
            "num_ok_files": ok_files,
            "num_bg_clips": len(self.bg_clips),
            "num_burst_clips": len(self.burst_clips),
        }

    def _sample_background(self, n: int, rng: random.Random) -> np.ndarray:
        if not self.bg_clips:
            return rng.normalvariate(0.0, 1.0) * np.ones((n,), dtype=np.float32)
        y = np.zeros((n,), dtype=np.float32)
        pos = 0
        while pos < n:
            c = self.bg_clips[rng.randrange(len(self.bg_clips))]
            if len(c) == 0:
                break
            take = min(len(c), n - pos)
            y[pos : pos + take] += c[:take]
            pos += take
        return y

    def _sample_bursts(self, n: int, burst_rate_hz: float, rng: random.Random) -> np.ndarray:
        y = np.zeros((n,), dtype=np.float32)
        if not self.burst_clips:
            return y
        dur_s = n / float(self.cfg.sample_rate)
        lam = max(0.0, float(burst_rate_hz) * dur_s)
        num_events = int(np.random.poisson(lam=lam))
        for _ in range(num_events):
            c = self.burst_clips[rng.randrange(len(self.burst_clips))]
            if len(c) < 8:
                continue
            pos = rng.randrange(0, max(1, n - len(c)))
            seg = c.copy()
            # attack-decay 包络，模拟突发性排气/气泡
            a = max(1, int(0.01 * self.cfg.sample_rate * rng.uniform(0.4, 1.2)))
            d = max(1, int(len(seg) * rng.uniform(0.4, 0.9)))
            env = np.ones_like(seg, dtype=np.float32)
            env[:a] *= np.linspace(0.0, 1.0, a, dtype=np.float32)
            if d > 1:
                env[-d:] *= np.linspace(1.0, 0.0, d, dtype=np.float32)
            gain = rng.uniform(0.5, 1.6)
            seg = seg * env * float(gain)
            take = min(len(seg), n - pos)
            y[pos : pos + take] += seg[:take]
        return y

    def generate(self, n: int, depth_norm: float, seed: int) -> Tuple[np.ndarray, Dict[str, Any]]:
        rng = random.Random(seed)
        bg = self._sample_background(n, rng).astype(np.float32)
        rate = self.cfg.burst_rate_hz_base + (
            self.cfg.burst_rate_hz_max - self.cfg.burst_rate_hz_base
        ) * float(np.clip(depth_norm, 0.0, 1.0))
        bursts = self._sample_bursts(n, rate, rng).astype(np.float32)
        noise = self.cfg.background_gain * bg + self.cfg.burst_gain * bursts
        rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
        if rms > 0:
            noise = noise / rms
        return noise.astype(np.float32), {
            "burst_rate_hz": float(rate),
            "num_bg_bank": len(self.bg_clips),
            "num_burst_bank": len(self.burst_clips),
        }


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> Tuple[np.ndarray, Dict[str, float]]:
    eps = 1e-12
    s_rms = float(np.sqrt(np.mean(clean * clean) + eps))
    n_rms = float(np.sqrt(np.mean(noise * noise) + eps))
    if n_rms <= eps:
        return clean.copy(), {"speech_rms": s_rms, "noise_rms": n_rms, "applied_snr_db": 99.0}
    target_ratio = 10.0 ** (float(snr_db) / 20.0)  # speech/noise
    scale = s_rms / (target_ratio * n_rms + eps)
    noisy = clean + noise * float(scale)
    mx = float(np.max(np.abs(noisy))) if len(noisy) else 0.0
    if mx > 0.999:
        noisy = noisy / mx * 0.999
    actual = float(
        20.0 * np.log10(
            (np.sqrt(np.mean(clean * clean) + eps)) / (np.sqrt(np.mean((noise * scale) ** 2) + eps) + eps)
        )
    )
    return noisy.astype(np.float32), {
        "speech_rms": s_rms,
        "noise_rms_unit": n_rms,
        "noise_scale": float(scale),
        "target_snr_db": float(snr_db),
        "applied_snr_db": actual,
    }


def normalize_loudness_proxy(
    wav: np.ndarray,
    target_lufs: float = -23.0,
    true_peak_dbfs: float = -2.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    轻量响度归一化（RMS 近似 LUFS）+ 峰值保护。
    说明：这里不做 BS.1770 精确门限积分，优先工程效率与批量稳定性。
    """
    eps = 1e-12
    if wav.size == 0:
        return wav.astype(np.float32), {
            "enabled": True,
            "method": "rms_proxy",
            "target_lufs": float(target_lufs),
            "true_peak_dbfs": float(true_peak_dbfs),
            "note": "empty_wav",
        }

    rms_before = float(np.sqrt(np.mean(wav * wav) + eps))
    peak_before = float(np.max(np.abs(wav)) + eps)
    db_before = float(20.0 * np.log10(rms_before + eps))

    peak_lim = float(10.0 ** (float(true_peak_dbfs) / 20.0))
    y = wav.astype(np.float32).copy()
    clipped_by_peak_limiter = False
    soft_limiter_used = False
    total_gain_db = 0.0

    # 迭代“增益 -> 软限幅”，尽量逼近目标响度，同时保证峰值上限。
    for _ in range(3):
        rms_now = float(np.sqrt(np.mean(y * y) + eps))
        db_now = float(20.0 * np.log10(rms_now + eps))
        gain_db = float(target_lufs - db_now)
        if gain_db > 0.1:
            y = y * float(10.0 ** (gain_db / 20.0))
            total_gain_db += gain_db

        peak_after_gain = float(np.max(np.abs(y)) + eps)
        if peak_after_gain > peak_lim:
            # 软限幅：比硬截断更保留可懂度，减少“增益后又整体缩回去”的问题。
            y = peak_lim * np.tanh(y / peak_lim)
            soft_limiter_used = True
            clipped_by_peak_limiter = True

    rms_after = float(np.sqrt(np.mean(y * y) + eps))
    peak_after = float(np.max(np.abs(y)) + eps)
    db_after = float(20.0 * np.log10(rms_after + eps))
    peak_dbfs_after = float(20.0 * np.log10(peak_after + eps))

    return y.astype(np.float32), {
        "enabled": True,
        "method": "rms_proxy",
        "target_lufs": float(target_lufs),
        "true_peak_dbfs": float(true_peak_dbfs),
        "rms_dbfs_before": db_before,
        "rms_dbfs_after": db_after,
        "applied_gain_db": float(total_gain_db),
        "peak_dbfs_after": peak_dbfs_after,
        "clipped_by_peak_limiter": bool(clipped_by_peak_limiter),
        "soft_limiter_used": bool(soft_limiter_used),
    }


def read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def collect_noise_audio_paths(noise_ref_jsonl: str, audio_key: str, max_files: int) -> List[str]:
    paths: List[str] = []
    for obj in read_jsonl(noise_ref_jsonl):
        p = str(obj.get(audio_key, "")).strip()
        if p and os.path.isfile(p):
            paths.append(p)
    # 去重保序
    seen = set()
    uniq = []
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        uniq.append(p)
    return uniq[:max_files]


def build_cosy_cfg(args: argparse.Namespace) -> CosyVoiceConfig:
    return CosyVoiceConfig(
        mode=args.cosyvoice_mode,
        sample_rate=args.sample_rate,
        model_dir=args.cosyvoice_model_dir,
        repo_dir=args.cosyvoice_repo_dir,
        instruct_mode=args.cosyvoice_instruct_mode,
        sft_spk_id=args.cosyvoice_sft_spk_id,
        prompt_wav=args.cosyvoice_prompt_wav,
        prompt_text=args.cosyvoice_prompt_text,
        instruct_text=args.cosyvoice_instruct_text,
        subprocess_cmd_template=args.cosyvoice_subprocess_cmd_template,
        extra_args=args.cosyvoice_extra_args,
        base_url=args.cosyvoice_base_url,
        prefer_text_frontend=not args.cosyvoice_disable_text_frontend,
        chunk_long_text=not args.cosyvoice_disable_chunk_long_text,
        chunk_max_chars=args.cosyvoice_chunk_max_chars,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="保留已有扩增文本，生成参数化深海退化平行语料")
    p.add_argument("--input_augmented_jsonl", type=str, required=True, help="已有 augmented_texts.jsonl")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--sample_rate", type=int, default=22050)
    p.add_argument("--seed", type=int, default=20260424)
    p.add_argument("--max_samples", type=int, default=0, help="0 表示全部")
    p.add_argument("--reuse_existing_ordinary", action="store_true", help="若 ordinary_wav 已存在则跳过TTS")
    p.add_argument(
        "--ordinary_audio_field",
        type=str,
        default="",
        help="若提供该字段名且行内路径存在，则优先把该音频作为 ordinary 源（跳过TTS）",
    )

    # 深度/SNR 生成网格：默认每条用其自身 depth_m，SNR 采用低SNR高退化区间
    p.add_argument("--depth_values", type=str, default="", help="逗号分隔，如: 12,25,44,65,88,114,130")
    p.add_argument("--snr_values", type=str, default="0,3,5", help="逗号分隔，如: 0,3,5")
    p.add_argument("--enable_loudness_norm", action="store_true", help="对输出 deepsea 音频做响度归一化")
    p.add_argument("--target_lufs", type=float, default=-23.0, help="响度目标（LUFS，RMS近似）")
    p.add_argument("--true_peak_dbfs", type=float, default=-2.0, help="峰值上限（dBFS）")

    # 噪声参考（真实深海语音）
    p.add_argument("--noise_ref_jsonl", type=str, required=True, help="用于提取非平稳噪声模型的真实参考集")
    p.add_argument("--noise_audio_key", type=str, default="audio")
    p.add_argument("--noise_max_files", type=int, default=500)

    # CosyVoice
    p.add_argument("--cosyvoice_mode", type=str, default="python_api", choices=["python_api", "subprocess", "http"])
    p.add_argument("--cosyvoice_model_dir", type=str, default="")
    p.add_argument("--cosyvoice_repo_dir", type=str, default="")
    p.add_argument("--cosyvoice_instruct_mode", action="store_true")
    p.add_argument("--cosyvoice_sft_spk_id", type=str, default="")
    p.add_argument("--cosyvoice_prompt_wav", type=str, default="")
    p.add_argument("--cosyvoice_prompt_text", type=str, default="")
    p.add_argument("--cosyvoice_instruct_text", type=str, default="")
    p.add_argument("--cosyvoice_subprocess_cmd_template", type=str, default='python inference.py --text "{text}" --output "{output_wav}" {extra_args}')
    p.add_argument("--cosyvoice_extra_args", type=str, default="")
    p.add_argument("--cosyvoice_base_url", type=str, default="http://127.0.0.1:50000/infer")
    p.add_argument("--cosyvoice_disable_text_frontend", action="store_true")
    p.add_argument("--cosyvoice_disable_chunk_long_text", action="store_true")
    p.add_argument("--cosyvoice_chunk_max_chars", type=int, default=24)
    return p


def _historical_main() -> None:
    from audio_augmentation.text_aug_cosyvoice_helium_pipeline import CosyVoiceAdapter, CosyVoiceConfig
    args = build_parser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_root = Path(args.output_dir)
    ordinary_root = out_root / "ordinary_wavs"
    deepsea_root = out_root / "deepsea_wavs"
    ensure_dir(out_root)
    ensure_dir(ordinary_root)
    ensure_dir(deepsea_root)

    rows = list(read_jsonl(args.input_augmented_jsonl))
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    if not rows:
        raise RuntimeError("输入 augmented jsonl 为空。")

    depth_grid = parse_float_list(args.depth_values)
    snr_grid = parse_float_list(args.snr_values)
    if not snr_grid:
        snr_grid = [12.0]

    deg_cfg = DegradationConfig(sample_rate=args.sample_rate)
    degrader = ParametricDeepSeaDegrader(deg_cfg)

    noise_cfg = NoiseModelConfig(sample_rate=args.sample_rate, max_noise_files=args.noise_max_files)
    noise_model = NonstationaryNoiseModel(noise_cfg)
    noise_paths = collect_noise_audio_paths(args.noise_ref_jsonl, args.noise_audio_key, args.noise_max_files)
    noise_summary = noise_model.fit(noise_paths)
    print(f"[NoiseModel] {json.dumps(noise_summary, ensure_ascii=False)}")

    # 仅在确实需要时初始化 CosyVoice，避免纯退化烟雾测试时的慢启动。
    need_tts = True
    if args.ordinary_audio_field:
        need_tts = False
        for row in rows:
            src = str(row.get(args.ordinary_audio_field, "")).strip()
            if not (src and os.path.isfile(src)):
                need_tts = True
                break
    tts = None
    if need_tts:
        cosy_cfg = build_cosy_cfg(args)
        tts = CosyVoiceAdapter(cosy_cfg)

    manifest_path = out_root / "manifest_parametric_deepsea.jsonl"
    profile_path = out_root / "parametric_deepsea_profile.json"

    generated = 0
    with open(manifest_path, "w", encoding="utf-8") as fout:
        for i, row in enumerate(rows):
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            uid = str(row.get("uid", f"u{i:06d}"))
            base_name = f"{uid}_{safe_name(text, max_len=48)}"
            ordinary_wav = ordinary_root / f"{base_name}.wav"

            reused_from_input = False
            if args.ordinary_audio_field:
                src = str(row.get(args.ordinary_audio_field, "")).strip()
                if src and os.path.isfile(src):
                    wav_src = load_audio_mono(src, args.sample_rate)
                    write_audio(str(ordinary_wav), wav_src, args.sample_rate)
                    reused_from_input = True

            if (not reused_from_input) and ((not args.reuse_existing_ordinary) or (not ordinary_wav.is_file())):
                if tts is None:
                    raise RuntimeError(
                        "当前样本缺少可复用 ordinary 音频，且未初始化 CosyVoice。"
                        "请检查 ordinary_audio_field 或关闭该选项。"
                    )
                tts.synthesize(text, str(ordinary_wav))

            wav = load_audio_mono(str(ordinary_wav), args.sample_rate)
            if wav.size == 0:
                continue

            # 若未给 depth grid，则默认用该条样本 depth_m（保持与原文本元信息一致）。
            if depth_grid:
                one_depths = depth_grid
            else:
                try:
                    one_depths = [float(row.get("depth_m", deg_cfg.depth_min_m))]
                except Exception:
                    one_depths = [deg_cfg.depth_min_m]

            for d in one_depths:
                d_tag = f"{d:.1f}".replace(".", "p")
                speech_deg, speech_meta = degrader.degrade_speech(wav, d)
                d_norm = float(speech_meta["speech_degradation"]["depth_norm"])
                for snr in snr_grid:
                    seed_local = args.seed + i * 10007 + int(round(d * 10)) * 31 + int(round(snr * 10))
                    noise, noise_meta = noise_model.generate(len(speech_deg), d_norm, seed=seed_local)
                    noisy, mix_meta = mix_at_snr(speech_deg, noise, snr)
                    loud_meta: Dict[str, Any] = {
                        "enabled": False,
                        "method": "none",
                    }
                    if args.enable_loudness_norm:
                        noisy, loud_meta = normalize_loudness_proxy(
                            noisy,
                            target_lufs=args.target_lufs,
                            true_peak_dbfs=args.true_peak_dbfs,
                        )

                    snr_tag = f"{snr:.1f}".replace(".", "p")
                    out_name = f"{base_name}__d{d_tag}m__snr{snr_tag}.wav"
                    out_wav = deepsea_root / out_name
                    write_audio(str(out_wav), noisy, args.sample_rate)

                    rec = dict(row)
                    rec.update(
                        {
                            "audio": str(out_wav),
                            "ordinary_wav": str(ordinary_wav),
                            "deepsea_wav": str(out_wav),
                            "sample_rate": int(args.sample_rate),
                            "depth_m_target": float(d),
                            "snr_db_target": float(snr),
                            "degradation": {
                                "route": "parametric_deepsea_generator_v1",
                                **speech_meta,
                                "nonstationary_noise": noise_meta,
                                "mix": mix_meta,
                                "loudness_norm": loud_meta,
                            },
                            "ordinary_source": (
                                f"row[{args.ordinary_audio_field}]"
                                if reused_from_input and args.ordinary_audio_field
                                else "cosyvoice_or_cached"
                            ),
                        }
                    )
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    generated += 1
                    if generated % 20 == 0:
                        print(f"[Progress] generated={generated}")

    profile = {
        "generator": "parametric_deepsea_generator_v1",
        "input_augmented_jsonl": args.input_augmented_jsonl,
        "output_manifest": str(manifest_path),
        "sample_rate": args.sample_rate,
        "num_input_rows": len(rows),
        "num_generated_rows": generated,
        "depth_grid": depth_grid if depth_grid else "use_row_depth_m",
        "snr_grid": snr_grid,
        "loudness_norm": {
            "enabled": bool(args.enable_loudness_norm),
            "method": "rms_proxy" if args.enable_loudness_norm else "none",
            "target_lufs": float(args.target_lufs),
            "true_peak_dbfs": float(args.true_peak_dbfs),
        },
        "degradation_config": asdict(deg_cfg),
        "noise_model_config": asdict(noise_cfg),
        "noise_model_summary": noise_summary,
        "noise_ref_jsonl": args.noise_ref_jsonl,
        "noise_ref_audio_key": args.noise_audio_key,
    }
    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)

    print(json.dumps({"manifest": str(manifest_path), "profile": str(profile_path), "generated": generated}, ensure_ascii=False, indent=2))


def main() -> None:
    raise SystemExit("legacy generation CLI retired: approved training assets and empirical calibration are required; depth/130 is not physical gas concentration.")


if __name__ == "__main__":
    main()
