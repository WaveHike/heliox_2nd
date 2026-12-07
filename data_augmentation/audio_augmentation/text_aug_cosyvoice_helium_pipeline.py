#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文本扩增 + CosyVoice + 氦氧风格变换 数据生成工程脚本

用途：
1. 从原始中文文本（txt/jsonl）生成扩增文本；
2. 调用 CosyVoice 生成普通中文语音；
3. 将普通中文语音做“氦氧风格变换”，得到合成中文氦语音；
4. 输出训练清单 manifest.jsonl，供后续 ASR 训练使用。

设计原则：
- 先把“文本扩增”与“语音生成/风格变换”完整串起来；
- CosyVoice 接口做成可插拔：支持 python_api / subprocess / http 三种方式；
- 代码尽量工程化、可直接继续扩展；
- 对关键新增模块用【改动】标记，方便你后续定位修改。

说明：
- 这是一份“完整工程脚本”，但 CosyVoice 的本地接口在不同版本仓库里可能略有差异；
  我已经做了多分支适配与报错提示。若你的 CosyVoice 本地接口名称不同，只需要改
  `CosyVoiceAdapter._synthesize_python_api()` 这一处即可。
- 该脚本默认把“氦氧风格变换”实现为一种可运行的 DSP 近似模拟，不是严格物理仿真；
  它的作用是先把整条低资源数据扩增链路跑通。你后面可以把这里替换成更强的声学模型。

依赖建议：
    pip install numpy scipy soundfile librosa requests

可选依赖：
    pip install pypinyin cn2an
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_builder.contracts import derived_record, new_output_dir
from data_preparation.dataset_config import file_sha256

import numpy as np
import soundfile as sf
from scipy import signal

try:
    import librosa
except Exception:
    librosa = None

try:
    import requests
except Exception:
    requests = None


# ============================================================
# 【改动1】全局配置
# ============================================================
@dataclass
class AugmentConfig:
    seed: int = 1234
    max_aug_per_text: int = 6
    enable_random_replace: bool = True
    enable_synonym_replace: bool = True
    enable_template_expand: bool = True
    dedup_keep_source: bool = True


@dataclass
class CosyVoiceConfig:
    mode: str = "subprocess"   # python_api / subprocess / http
    sample_rate: int = 22050
    output_format: str = "wav"
    # python_api
    model_dir: str = ""
    repo_dir: str = ""
    instruct_mode: bool = False
    sft_spk_id: str = ""
    prompt_wav: str = ""
    prompt_text: str = ""
    instruct_text: str = ""
    # subprocess
    subprocess_cmd_template: str = (
        'python inference.py --text "{text}" --output "{output_wav}" '
        '{extra_args}'
    )
    extra_args: str = ""
    # http
    base_url: str = "http://127.0.0.1:50000/infer"
    timeout_sec: int = 120
    http_text_field: str = "text"
    http_prompt_wav_field: str = "prompt_wav"
    http_prompt_text_field: str = "prompt_text"
    http_instruct_text_field: str = "instruct_text"
    http_response_audio_field: str = "audio_base64"
    # 默认启用 text_frontend，提升中文文本与语音的一致性
    prefer_text_frontend: bool = True
    # 长句分段生成，降低 zero-shot 下的语义跑偏风险
    chunk_long_text: bool = True
    chunk_max_chars: int = 24


@dataclass
class HeliumStyleConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    formant_shift_ratio: float = 1.35
    envelope_smooth_bins: int = 21
    envelope_sharpness: float = 1.0
    hf_tilt_db_per_oct: float = -2.0
    add_breath_noise: bool = False
    breath_noise_level: float = 0.002
    normalize_peak: float = 0.98


@dataclass
class AdaptiveHelioxConfig:
    enable: bool = False
    reference_jsonl: str = ""
    group_field: str = "depth_m"
    max_ref_samples: int = 0
    strength: float = 1.0
    auto_breath_noise: bool = False
    profile_out: str = ""


@dataclass
class OutputConfig:
    output_dir: str = "./augmented_corpus"
    ordinary_dir: str = "ordinary_wavs"
    helium_dir: str = "helium_wavs"
    manifest_name: str = "manifest.jsonl"
    save_intermediate_texts: bool = True
    augmented_texts_name: str = "augmented_texts.jsonl"


# ============================================================
# 基础工具
# ============================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def read_texts_from_txt(path: str) -> List[str]:
    texts: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if t:
                texts.append(t)
    return texts


def read_texts_from_jsonl(path: str, text_key: str = "text") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = str(obj.get(text_key, "")).strip()
            if txt:
                obj["_text"] = txt
                rows.append(obj)
    return rows


def write_audio(path: str, wav: np.ndarray, sr: int) -> None:
    ensure_dir(Path(path).parent)
    sf.write(path, wav, sr)


def read_audio(path: str, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(path)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if target_sr is not None and sr != target_sr:
        if librosa is not None:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        else:
            new_len = max(1, int(round(len(wav) * float(target_sr) / float(sr))))
            wav = signal.resample(wav, new_len).astype(np.float32)
        sr = target_sr
    mx = np.max(np.abs(wav)) if len(wav) > 0 else 0.0
    if mx > 0:
        wav = wav / mx
    return wav, sr


def safe_name(text: str, max_len: int = 48) -> str:
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "_", text)
    return text[:max_len] if len(text) > max_len else text


# ============================================================
# 【改动2】中文文本扩增器
# ============================================================
class ChineseTextAugmentor:
    def __init__(self, cfg: AugmentConfig):
        self.cfg = cfg
        self.synonyms = {
            "开始": ["启动", "开始执行"],
            "停止": ["终止",  "停止执行"],
            "上浮": ["上升", "开始上浮", "向上移动"],
            "下潜": ["下降", "继续下潜", "向下移动"],
            "正常": ["良好", "稳定", "无异常"],
            "异常": ["不正常", "故障", "异常情况"],
            "报告": ["汇报", "反馈", "说明"],
            "确认": ["核实", "确认一下", "再次确认"],
            "通信": ["通话", "联络", "通讯"],
            "深度": ["下潜深度", "当前深度", "水深"],
            "压力": ["压强", "当前压力", "舱压"],
            "设备": ["装置", "系统", "设备系统"],
            "返回": ["返航", "返回原位", "返回舱内"],
        }
        self.templates = [
            "请{cmd}",
            "现在{cmd}",
            "收到后立即{cmd}",
            "请确认并{cmd}",
            "执行完毕后{cmd}",
            "当前指令：{cmd}",
            "请报告{slot}",
            "现在报告{slot}",
            "立即确认{slot}",
        ]
        self.slot_values = [
            "当前深度", "当前压力", "设备状态", "通信情况", "供气状态", "环境情况",
            "减压进度", "作业状态"
        ]
        self.random_vocab = [
            "开始", "停止", "确认", "报告", "继续", "立即", "当前", "保持", "上浮", "下潜",
            "深度", "压力", "设备", "通信", "供气", "正常", "异常", "返回", "减压", "等待"
        ]

    def synonym_replace(self, text: str) -> List[Tuple[str, str]]:
        outs: List[Tuple[str, str]] = []
        for k, vs in self.synonyms.items():
            if k in text:
                for v in vs:
                    outs.append((text.replace(k, v), f"synonym:{k}->{v}"))
        return outs

    def template_expand(self, text: str) -> List[Tuple[str, str]]:
        outs: List[Tuple[str, str]] = []
        for tpl in self.templates:
            if "{cmd}" in tpl:
                outs.append((tpl.format(cmd=text), f"template:{tpl}"))
            if "{slot}" in tpl:
                for s in self.slot_values:
                    outs.append((tpl.format(slot=s), f"template:{tpl}:{s}"))
        return outs

    def random_replace(self, text: str, n: int = 2) -> List[Tuple[str, str]]:
        outs: List[Tuple[str, str]] = []
        chars = list(text)
        candidate_positions = [i for i, ch in enumerate(chars) if ch not in "，。！？；：,.!?;:" and ch.strip()]
        if not candidate_positions:
            return outs
        for _ in range(n):
            pos = random.choice(candidate_positions)
            repl = random.choice(self.random_vocab)
            new_text = text[:pos] + repl + text[pos+1:]
            outs.append((new_text, f"random_replace@{pos}:{repl}"))
        return outs

    def augment_one(self, text: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if self.cfg.dedup_keep_source:
            results.append({"source_text": text, "aug_text": text, "method": "source"})
        if self.cfg.enable_synonym_replace:
            results.extend({"source_text": text, "aug_text": t, "method": m} for t, m in self.synonym_replace(text))
        if self.cfg.enable_template_expand:
            results.extend({"source_text": text, "aug_text": t, "method": m} for t, m in self.template_expand(text))
        if self.cfg.enable_random_replace:
            results.extend({"source_text": text, "aug_text": t, "method": m} for t, m in self.random_replace(text))

        dedup: List[Dict[str, Any]] = []
        seen = set()
        for x in results:
            aug = re.sub(r"\s+", "", x["aug_text"].strip())
            if not aug:
                continue
            if aug in seen:
                continue
            seen.add(aug)
            item = dict(x)
            item["aug_text"] = aug
            dedup.append(item)
            if len(dedup) >= self.cfg.max_aug_per_text:
                break
        return dedup


# ============================================================
# 【改动3】CosyVoice 适配器
# ============================================================
class CosyVoiceAdapter:
    def __init__(self, cfg: CosyVoiceConfig):
        self.cfg = cfg
        self._cosyvoice = None
        self._init_if_needed()

    def _inject_cosyvoice_paths(self) -> None:
        if self.cfg.mode != "python_api":
            return
        repo_candidates: List[Path] = []
        if self.cfg.repo_dir:
            repo_candidates.append(Path(self.cfg.repo_dir))
        env_repo = os.environ.get("COSYVOICE_REPO", "").strip()
        if env_repo:
            repo_candidates.append(Path(env_repo))
        project_root = Path(__file__).resolve().parents[2]
        repo_candidates.append(project_root / "third_party" / "CosyVoice")

        for repo in repo_candidates:
            if not repo.exists():
                continue
            repo_str = str(repo)
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)
            matcha = repo / "third_party" / "Matcha-TTS"
            if matcha.exists():
                matcha_str = str(matcha)
                if matcha_str not in sys.path:
                    sys.path.insert(0, matcha_str)

    def _init_if_needed(self) -> None:
        if self.cfg.mode != "python_api":
            return
        if not self.cfg.model_dir:
            raise ValueError("python_api 模式下必须提供 --cosyvoice_model_dir")
        self._inject_cosyvoice_paths()
        # 尽量兼容不同版本目录结构
        import_candidates = [
            ("cosyvoice.cli.cosyvoice", "AutoModel"),
            ("cosyvoice.cli.cosyvoice", "CosyVoice"),
            ("cosyvoice.cli.cosyvoice", "CosyVoice2"),
            ("CosyVoice", "CosyVoice"),
        ]
        last_err = None
        for module_name, cls_name in import_candidates:
            try:
                mod = __import__(module_name, fromlist=[cls_name])
                cls = getattr(mod, cls_name)
                if cls_name == "AutoModel":
                    self._cosyvoice = cls(model_dir=self.cfg.model_dir)
                else:
                    self._cosyvoice = cls(self.cfg.model_dir)
                return
            except Exception as e:
                last_err = e
        raise RuntimeError(
            f"python_api 模式初始化 CosyVoice 失败。"
            f"请检查本地安装/仓库路径，或改用 subprocess/http 模式。最后错误：{last_err}"
        )

    def synthesize(self, text: str, out_wav: str) -> str:
        ensure_dir(Path(out_wav).parent)
        if self.cfg.mode == "python_api":
            self._synthesize_python_api(text, out_wav)
        elif self.cfg.mode == "subprocess":
            self._synthesize_subprocess(text, out_wav)
        elif self.cfg.mode == "http":
            self._synthesize_http(text, out_wav)
        else:
            raise ValueError(f"不支持的 CosyVoice mode: {self.cfg.mode}")
        return out_wav

    def _extract_audio_sr_from_any(self, one: Any) -> Optional[Tuple[np.ndarray, int]]:
        if isinstance(one, (list, tuple)) and len(one) > 0:
            one = one[0]
        if isinstance(one, dict):
            sr = int(
                one.get(
                    "sr",
                    one.get("sample_rate", one.get("sampling_rate", self.cfg.sample_rate)),
                )
            )
            for k in ("audio", "tts_speech", "wav"):
                if k in one:
                    audio = one[k]
                    if hasattr(audio, "detach"):
                        audio = audio.detach().cpu().numpy()
                    audio = np.asarray(audio, dtype=np.float32).squeeze()
                    return audio, sr
            return None
        if isinstance(one, np.ndarray):
            return one.astype(np.float32).squeeze(), int(self.cfg.sample_rate)
        if hasattr(one, "detach"):
            arr = one.detach().cpu().numpy()
            return np.asarray(arr, dtype=np.float32).squeeze(), int(self.cfg.sample_rate)
        return None

    def _materialize_result_to_audio(self, result: Any) -> Tuple[np.ndarray, int]:
        if (
            hasattr(result, "__iter__")
            and not isinstance(result, (list, tuple, dict, np.ndarray, str, bytes))
        ):
            chunks: List[np.ndarray] = []
            target_sr: Optional[int] = None
            for chunk in result:
                parsed = self._extract_audio_sr_from_any(chunk)
                if parsed is None:
                    continue
                audio, sr = parsed
                if audio is None or len(audio) == 0:
                    continue
                if target_sr is None:
                    target_sr = int(sr)
                elif int(sr) != int(target_sr):
                    new_len = max(1, int(round(len(audio) * float(target_sr) / float(sr))))
                    audio = signal.resample(audio, new_len).astype(np.float32)
                chunks.append(audio.astype(np.float32))
            if not chunks:
                raise RuntimeError("CosyVoice python_api 返回了空的生成器结果")
            return np.concatenate(chunks, axis=0), int(target_sr or self.cfg.sample_rate)
        parsed = self._extract_audio_sr_from_any(result)
        if parsed is not None:
            audio, sr = parsed
            return audio.astype(np.float32), int(sr)
        raise RuntimeError("无法解析 CosyVoice python_api 返回结果，请根据你的本地接口调整 _materialize_result_to_audio")

    def _split_text_for_tts(self, text: str) -> List[str]:
        t = str(text).strip()
        if not t:
            return []
        max_chars = max(8, int(self.cfg.chunk_max_chars))
        if not bool(self.cfg.chunk_long_text) or len(t) <= max_chars:
            return [t]
        # 先按常见标点切分，再做定长兜底切块
        parts = [x.strip() for x in re.split(r"[，,。！？!?；;]", t) if x.strip()]
        if not parts:
            parts = [t]
        segs: List[str] = []
        for p in parts:
            if len(p) <= max_chars:
                segs.append(p)
                continue
            i = 0
            while i < len(p):
                seg = p[i:i + max_chars].strip()
                if seg:
                    segs.append(seg)
                i += max_chars
        return segs or [t]

    def _write_result_from_python_api(self, result: Any, out_wav: str) -> None:
        audio, sr = self._materialize_result_to_audio(result)
        write_audio(out_wav, audio, sr)

    def _call_with_optional_text_frontend(self, fn: Any, *args: Any) -> Any:
        # 经验：中文场景下 text_frontend=True 更稳定，先尝试首选值，再做兼容回退。
        tried = []
        for v in ([self.cfg.prefer_text_frontend, (not self.cfg.prefer_text_frontend)]):
            try:
                return fn(*args, text_frontend=v)
            except TypeError:
                # 某些版本接口没有 text_frontend 参数
                break
            except Exception as e:
                tried.append((v, str(e)))
                continue
        try:
            return fn(*args)
        except Exception as e:
            if tried:
                details = " | ".join([f"text_frontend={v}: {msg}" for v, msg in tried])
                raise RuntimeError(f"CosyVoice 调用失败。{details} | no-arg-call: {e}")
            raise

    def _auto_pick_sft_spk(self, cv: Any) -> str:
        if self.cfg.sft_spk_id:
            return self.cfg.sft_spk_id
        if not hasattr(cv, "list_available_spks"):
            return ""
        try:
            spks = cv.list_available_spks()
            if spks:
                return str(spks[0])
        except Exception:
            return ""
        return ""

    def _synthesize_python_api(self, text: str, out_wav: str) -> None:
        cv = self._cosyvoice
        try:
            # 1) instruct 模式
            if self.cfg.instruct_mode:
                if self.cfg.prompt_wav and hasattr(cv, "inference_instruct2"):
                    result = self._call_with_optional_text_frontend(
                        cv.inference_instruct2, text, self.cfg.instruct_text, self.cfg.prompt_wav
                    )
                    self._write_result_from_python_api(result, out_wav)
                    return
                if hasattr(cv, "inference_instruct"):
                    spk_id = self._auto_pick_sft_spk(cv)
                    if spk_id:
                        result = self._call_with_optional_text_frontend(
                            cv.inference_instruct, text, spk_id, self.cfg.instruct_text
                        )
                        self._write_result_from_python_api(result, out_wav)
                        return
            # 2) zero-shot 模式
            if self.cfg.prompt_wav and hasattr(cv, "inference_zero_shot"):
                prompt_text = self.cfg.prompt_text if self.cfg.prompt_text else text
                segs = self._split_text_for_tts(text)
                audios: List[np.ndarray] = []
                target_sr: Optional[int] = None
                for seg in segs:
                    result = self._call_with_optional_text_frontend(
                        cv.inference_zero_shot, seg, prompt_text, self.cfg.prompt_wav
                    )
                    seg_audio, seg_sr = self._materialize_result_to_audio(result)
                    if target_sr is None:
                        target_sr = int(seg_sr)
                    elif int(seg_sr) != int(target_sr):
                        new_len = max(1, int(round(len(seg_audio) * float(target_sr) / float(seg_sr))))
                        seg_audio = signal.resample(seg_audio, new_len).astype(np.float32)
                    audios.append(seg_audio.astype(np.float32))
                if not audios:
                    raise RuntimeError("zero-shot 生成为空")
                final_audio = np.concatenate(audios, axis=0)
                write_audio(out_wav, final_audio, int(target_sr or self.cfg.sample_rate))
                return
            # 3) sft 模式
            if hasattr(cv, "inference_sft"):
                spk_id = self._auto_pick_sft_spk(cv)
                if spk_id:
                    result = self._call_with_optional_text_frontend(cv.inference_sft, text, spk_id)
                    self._write_result_from_python_api(result, out_wav)
                    return
            # 4) 最后兜底：有些版本可能叫 inference
            if hasattr(cv, "inference"):
                try:
                    result = cv.inference(text)
                    self._write_result_from_python_api(result, out_wav)
                    return
                except TypeError:
                    pass
                try:
                    result = cv.inference(tts_text=text)
                    self._write_result_from_python_api(result, out_wav)
                    return
                except TypeError:
                    pass
                result = cv.inference(text=text)
                self._write_result_from_python_api(result, out_wav)
                return
        except Exception as e:
            raise RuntimeError(f"CosyVoice python_api 推理失败：{e}")
        raise RuntimeError(
            "找不到可用的 CosyVoice 推理接口。请至少提供 --cosyvoice_prompt_wav（zero-shot），"
            "或确保模型有可用 sft speaker。也可以切换到 subprocess/http 模式。"
        )

    def _synthesize_subprocess(self, text: str, out_wav: str) -> None:
        cmd = self.cfg.subprocess_cmd_template.format(
            text=text.replace('"', "'"),
            output_wav=out_wav,
            prompt_wav=self.cfg.prompt_wav,
            prompt_text=self.cfg.prompt_text.replace('"', "'") if self.cfg.prompt_text else "",
            instruct_text=self.cfg.instruct_text.replace('"', "'") if self.cfg.instruct_text else "",
            extra_args=self.cfg.extra_args,
        )
        result = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"CosyVoice subprocess 推理失败:\nCMD={cmd}\nSTDERR={result.stderr}")
        if not os.path.isfile(out_wav):
            raise RuntimeError(f"CosyVoice subprocess 已执行，但未发现输出文件：{out_wav}\nSTDOUT={result.stdout}")

    def _synthesize_http(self, text: str, out_wav: str) -> None:
        if requests is None:
            raise RuntimeError("http 模式需要 requests，请先 pip install requests")
        payload: Dict[str, Any] = {
            self.cfg.http_text_field: text,
        }
        if self.cfg.prompt_wav:
            payload[self.cfg.http_prompt_wav_field] = self.cfg.prompt_wav
        if self.cfg.prompt_text:
            payload[self.cfg.http_prompt_text_field] = self.cfg.prompt_text
        if self.cfg.instruct_text:
            payload[self.cfg.http_instruct_text_field] = self.cfg.instruct_text
        resp = requests.post(self.cfg.base_url, json=payload, timeout=self.cfg.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        if self.cfg.http_response_audio_field not in data:
            raise RuntimeError(f"HTTP 返回中不存在字段 {self.cfg.http_response_audio_field}: {data.keys()}")
        audio_bytes = base64.b64decode(data[self.cfg.http_response_audio_field])
        wav, sr = sf.read(io.BytesIO(audio_bytes))
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        write_audio(out_wav, wav.astype(np.float32), sr)


# ============================================================
# 【改动4】氦氧风格变换（可运行版近似模拟）
# ============================================================
class HeliumStyleTransformer:
    def __init__(self, cfg: HeliumStyleConfig, adaptive_cfg: Optional[AdaptiveHelioxConfig] = None):
        self.cfg = cfg
        self.adaptive_cfg = adaptive_cfg or AdaptiveHelioxConfig()
        self.adaptive_profile: Optional[Dict[str, Any]] = None

    @staticmethod
    def _to_float_or_none(x: Any) -> Optional[float]:
        if x is None:
            return None
        try:
            v = float(x)
            if math.isfinite(v):
                return v
        except Exception:
            return None
        return None

    @staticmethod
    def _safe_mean(xs: List[float], default: float = 0.0) -> float:
        if not xs:
            return float(default)
        return float(sum(xs) / max(len(xs), 1))

    @staticmethod
    def _normalize_group_key(value: Any) -> str:
        if value is None:
            return "__default__"
        if isinstance(value, (int, float)):
            fv = float(value)
            if not math.isfinite(fv):
                return "__default__"
            if abs(fv - round(fv)) < 1e-6:
                return str(int(round(fv)))
            return f"{fv:.3f}"
        s = str(value).strip()
        if not s:
            return "__default__"
        try:
            fv = float(s)
            if math.isfinite(fv):
                if abs(fv - round(fv)) < 1e-6:
                    return str(int(round(fv)))
                return f"{fv:.3f}"
        except Exception:
            pass
        return s

    def _compute_audio_stats(self, wav: np.ndarray, sr: int) -> Dict[str, float]:
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)
        if len(wav) < 64:
            return {"hf_ratio_db": 0.0, "zcr": 0.0, "centroid_hz": float(sr) * 0.25}

        noverlap = max(0, self.cfg.win_length - self.cfg.hop_length)
        freqs, _, zxx = signal.stft(
            wav,
            fs=sr,
            nperseg=self.cfg.win_length,
            noverlap=noverlap,
            nfft=self.cfg.n_fft,
            window="hann",
            boundary=None,
            padded=False,
        )
        if zxx.size == 0:
            return {"hf_ratio_db": 0.0, "zcr": 0.0, "centroid_hz": float(sr) * 0.25}

        power = np.abs(zxx).astype(np.float32) ** 2 + 1e-12
        low_mask = (freqs >= 300.0) & (freqs < 1200.0)
        high_mask = (freqs >= 2000.0) & (freqs < min(7000.0, sr * 0.49))
        if not np.any(low_mask):
            low_mask = freqs < min(1200.0, sr * 0.25)
        if not np.any(high_mask):
            high_mask = freqs > min(2000.0, sr * 0.2)

        low_e = float(np.mean(power[low_mask])) if np.any(low_mask) else 1e-12
        high_e = float(np.mean(power[high_mask])) if np.any(high_mask) else 1e-12
        hf_ratio_db = float(10.0 * np.log10((high_e + 1e-12) / (low_e + 1e-12)))

        zcr = float(np.mean(np.abs(np.diff((wav >= 0).astype(np.float32)))))
        centroid = float(np.sum(power * freqs[:, None]) / (np.sum(power) + 1e-12))
        return {"hf_ratio_db": hf_ratio_db, "zcr": zcr, "centroid_hz": centroid}

    def build_adaptive_profile(self, reference_jsonl: str) -> Optional[Dict[str, Any]]:
        if not self.adaptive_cfg.enable:
            return None
        ref_path = Path(reference_jsonl)
        if not ref_path.is_file():
            raise FileNotFoundError(f"自适应参考 jsonl 不存在: {reference_jsonl}")

        ref_rows: List[Tuple[str, str, Optional[float]]] = []
        with open(ref_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                audio_path = str(obj.get("audio", "")).strip()
                if not audio_path or (not Path(audio_path).is_file()):
                    continue
                group_val = obj.get(self.adaptive_cfg.group_field, None)
                if group_val in (None, ""):
                    for fallback_key in ("depth_m", "depth_name", "concentration"):
                        if obj.get(fallback_key, None) not in (None, ""):
                            group_val = obj.get(fallback_key)
                            break
                group_key = self._normalize_group_key(group_val)
                depth_val = self._to_float_or_none(obj.get("depth_m", None))
                ref_rows.append((audio_path, group_key, depth_val))

        if self.adaptive_cfg.max_ref_samples > 0 and len(ref_rows) > self.adaptive_cfg.max_ref_samples:
            rng = random.Random(20260420)
            ref_rows = rng.sample(ref_rows, self.adaptive_cfg.max_ref_samples)

        group_stats: Dict[str, List[Dict[str, float]]] = {}
        group_depth_vals: Dict[str, List[float]] = {}
        all_stats: List[Dict[str, float]] = []
        num_ok = 0
        for audio_path, group_key, depth_val in ref_rows:
            try:
                wav, sr = sf.read(audio_path, dtype="float32")
                if wav.ndim == 2:
                    wav = wav.mean(axis=1)
                wav = wav.astype(np.float32)
                if sr != self.cfg.sample_rate:
                    new_len = max(1, int(round(len(wav) * float(self.cfg.sample_rate) / float(sr))))
                    wav = signal.resample(wav, new_len).astype(np.float32)
                    sr = self.cfg.sample_rate
                mx = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
                if mx > 0:
                    wav = wav / mx
                stats = self._compute_audio_stats(wav, sr)
            except Exception:
                continue

            group_stats.setdefault(group_key, []).append(stats)
            if depth_val is not None:
                group_depth_vals.setdefault(group_key, []).append(depth_val)
            all_stats.append(stats)
            num_ok += 1

        if num_ok == 0:
            print("[adaptive-heliox] 未能从参考集提取到有效声学统计，退回固定参数模式")
            self.adaptive_profile = None
            return None

        global_stats = {
            "hf_ratio_db": self._safe_mean([x["hf_ratio_db"] for x in all_stats], default=0.0),
            "zcr": self._safe_mean([x["zcr"] for x in all_stats], default=0.0),
            "centroid_hz": self._safe_mean([x["centroid_hz"] for x in all_stats], default=self.cfg.sample_rate * 0.25),
        }
        depth_values = [v for vs in group_depth_vals.values() for v in vs]
        depth_min = min(depth_values) if depth_values else None
        depth_max = max(depth_values) if depth_values else None
        has_depth_range = (
            depth_min is not None and depth_max is not None and (depth_max - depth_min) > 1e-6
        )

        strength = float(np.clip(self.adaptive_cfg.strength, 0.0, 2.0))
        mapped_groups: Dict[str, Dict[str, Any]] = {}
        for group_key, items in group_stats.items():
            g_hf = self._safe_mean([x["hf_ratio_db"] for x in items], default=global_stats["hf_ratio_db"])
            g_zcr = self._safe_mean([x["zcr"] for x in items], default=global_stats["zcr"])
            g_cent = self._safe_mean([x["centroid_hz"] for x in items], default=global_stats["centroid_hz"])
            depth_vals = group_depth_vals.get(group_key, [])
            depth_mean = self._safe_mean(depth_vals, default=math.nan) if depth_vals else None

            depth_norm = 0.5
            if has_depth_range and depth_mean is not None and math.isfinite(depth_mean):
                depth_norm = float((depth_mean - depth_min) / (depth_max - depth_min))
                depth_norm = float(np.clip(depth_norm, 0.0, 1.0))

            hf_delta = g_hf - global_stats["hf_ratio_db"]
            zcr_delta = g_zcr - global_stats["zcr"]
            formant_ratio = float(
                np.clip(
                    self.cfg.formant_shift_ratio + strength * (0.15 * depth_norm + 0.03 * hf_delta),
                    1.08,
                    1.90,
                )
            )
            hf_tilt = float(
                np.clip(
                    self.cfg.hf_tilt_db_per_oct + strength * (0.90 * hf_delta),
                    -6.0,
                    4.0,
                )
            )
            breath_noise_level = float(
                np.clip(
                    self.cfg.breath_noise_level * (1.0 + strength * max(0.0, zcr_delta * 16.0)),
                    0.0005,
                    0.02,
                )
            )
            add_breath_noise = bool(
                self.cfg.add_breath_noise
                or (self.adaptive_cfg.auto_breath_noise and zcr_delta > 0.003)
            )

            mapped_groups[group_key] = {
                "num_ref": len(items),
                "depth_mean": depth_mean,
                "acoustic_stats": {
                    "hf_ratio_db": g_hf,
                    "zcr": g_zcr,
                    "centroid_hz": g_cent,
                    "hf_delta_db_vs_global": hf_delta,
                    "zcr_delta_vs_global": zcr_delta,
                },
                "transform_params": {
                    "formant_shift_ratio": formant_ratio,
                    "hf_tilt_db_per_oct": hf_tilt,
                    "add_breath_noise": add_breath_noise,
                    "breath_noise_level": breath_noise_level,
                },
            }

        self.adaptive_profile = {
            "enabled": True,
            "group_field": self.adaptive_cfg.group_field,
            "reference_jsonl": str(ref_path),
            "num_ref_samples_used": num_ok,
            "global_acoustic_stats": global_stats,
            "depth_range": {"min": depth_min, "max": depth_max},
            "strength": strength,
            "default_transform_params": {
                "formant_shift_ratio": self.cfg.formant_shift_ratio,
                "hf_tilt_db_per_oct": self.cfg.hf_tilt_db_per_oct,
                "add_breath_noise": self.cfg.add_breath_noise,
                "breath_noise_level": self.cfg.breath_noise_level,
            },
            "groups": mapped_groups,
        }
        print(
            f"[adaptive-heliox] 已构建自适应参数: ref={num_ok} 条, "
            f"group_field={self.adaptive_cfg.group_field}, groups={len(mapped_groups)}"
        )
        return self.adaptive_profile

    def _pick_group_key(self, row_meta: Optional[Dict[str, Any]]) -> str:
        if not row_meta:
            return "__default__"
        candidates = [
            row_meta.get(self.adaptive_cfg.group_field, None),
            row_meta.get("depth_m", None),
            row_meta.get("depth_name", None),
            row_meta.get("concentration", None),
        ]
        for x in candidates:
            if x not in (None, ""):
                return self._normalize_group_key(x)
        return "__default__"

    def _resolve_cfg_for_row(self, row_meta: Optional[Dict[str, Any]]) -> Tuple[HeliumStyleConfig, Dict[str, Any]]:
        if not self.adaptive_cfg.enable or not self.adaptive_profile:
            return self.cfg, {
                "adaptive_enabled": False,
                "group_key": "__default__",
                "formant_shift_ratio": self.cfg.formant_shift_ratio,
                "hf_tilt_db_per_oct": self.cfg.hf_tilt_db_per_oct,
                "add_breath_noise": self.cfg.add_breath_noise,
                "breath_noise_level": self.cfg.breath_noise_level,
            }

        group_key = self._pick_group_key(row_meta)
        groups = self.adaptive_profile.get("groups", {})
        matched = group_key in groups
        params = (
            groups[group_key]["transform_params"]
            if matched
            else self.adaptive_profile.get("default_transform_params", {})
        )
        cfg = replace(
            self.cfg,
            formant_shift_ratio=float(params.get("formant_shift_ratio", self.cfg.formant_shift_ratio)),
            hf_tilt_db_per_oct=float(params.get("hf_tilt_db_per_oct", self.cfg.hf_tilt_db_per_oct)),
            add_breath_noise=bool(params.get("add_breath_noise", self.cfg.add_breath_noise)),
            breath_noise_level=float(params.get("breath_noise_level", self.cfg.breath_noise_level)),
        )
        return cfg, {
            "adaptive_enabled": True,
            "group_field": self.adaptive_cfg.group_field,
            "group_key": group_key,
            "group_matched": matched,
            "formant_shift_ratio": cfg.formant_shift_ratio,
            "hf_tilt_db_per_oct": cfg.hf_tilt_db_per_oct,
            "add_breath_noise": cfg.add_breath_noise,
            "breath_noise_level": cfg.breath_noise_level,
        }

    def _smooth_envelope(self, mag: np.ndarray, smooth_bins: int) -> np.ndarray:
        kernel = np.ones(smooth_bins, dtype=np.float32) / float(smooth_bins)
        env = np.stack([np.convolve(frame, kernel, mode="same") for frame in mag.T], axis=1)
        return np.maximum(env, 1e-8)

    def _warp_envelope_up(self, env: np.ndarray, ratio: float) -> np.ndarray:
        # env: [F, T]，把谱包络沿频率轴向高频拉伸，相当于 formant up-shift
        F, T = env.shape
        x_src = np.arange(F, dtype=np.float32)
        x_tgt = np.arange(F, dtype=np.float32) / max(ratio, 1e-6)
        warped = np.zeros_like(env)
        for t in range(T):
            warped[:, t] = np.interp(x_tgt, x_src, env[:, t], left=env[0, t], right=env[-1, t])
        return np.maximum(warped, 1e-8)

    def _apply_hf_tilt(self, mag: np.ndarray, cfg: HeliumStyleConfig) -> np.ndarray:
        freqs = np.linspace(1.0, cfg.sample_rate / 2.0, mag.shape[0], dtype=np.float32)
        gain_db = cfg.hf_tilt_db_per_oct * np.log2(freqs / 500.0)
        gain_db = np.clip(gain_db, -18.0, 12.0)
        gain = (10.0 ** (gain_db / 20.0)).astype(np.float32)
        return mag * gain[:, None]

    def transform(
        self,
        wav: np.ndarray,
        sr: int,
        row_meta: Optional[Dict[str, Any]] = None,
        return_params: bool = False,
    ) -> Any:
        cfg, applied = self._resolve_cfg_for_row(row_meta)
        if sr != cfg.sample_rate:
            if librosa is None:
                raise RuntimeError("氦氧风格变换遇到采样率不匹配，需要 librosa 重采样")
            wav = librosa.resample(wav, orig_sr=sr, target_sr=cfg.sample_rate)
            sr = cfg.sample_rate
        if librosa is None:
            # 没有 librosa 时，退化为一个简单高频增强 + 轻量滤波版本
            y = signal.lfilter([1.0, -0.96], [1.0], wav).astype(np.float32)
            if cfg.add_breath_noise:
                y = y + (np.random.randn(len(y)).astype(np.float32) * cfg.breath_noise_level)
            if np.max(np.abs(y)) > 0:
                y = y / np.max(np.abs(y)) * cfg.normalize_peak
            return (y, applied) if return_params else y

        S = librosa.stft(
            wav,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window="hann",
        )
        mag = np.abs(S).astype(np.float32)
        pha = np.angle(S).astype(np.float32)

        env = self._smooth_envelope(mag, cfg.envelope_smooth_bins)
        fine = mag / np.maximum(env, 1e-8)
        warped_env = self._warp_envelope_up(env ** cfg.envelope_sharpness, cfg.formant_shift_ratio)
        new_mag = warped_env * fine
        new_mag = self._apply_hf_tilt(new_mag, cfg)

        if cfg.add_breath_noise:
            noise = np.random.randn(*new_mag.shape).astype(np.float32) * cfg.breath_noise_level
            new_mag = np.maximum(new_mag + noise, 1e-8)

        S2 = new_mag * np.exp(1j * pha)
        y = librosa.istft(
            S2,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window="hann",
            length=len(wav),
        ).astype(np.float32)
        mx = np.max(np.abs(y)) if len(y) > 0 else 0.0
        if mx > 0:
            y = y / mx * cfg.normalize_peak
        return (y, applied) if return_params else y


# ============================================================
# 【改动5】数据生成主流程
# ============================================================
class CorpusBuilder:
    def __init__(
        self,
        aug_cfg: AugmentConfig,
        cosy_cfg: CosyVoiceConfig,
        helium_cfg: HeliumStyleConfig,
        adaptive_heliox_cfg: Optional[AdaptiveHelioxConfig],
        out_cfg: OutputConfig,
    ):
        new_output_dir(out_cfg.output_dir)
        self.augmentor = ChineseTextAugmentor(aug_cfg)
        self.tts = CosyVoiceAdapter(cosy_cfg)
        self.helium = HeliumStyleTransformer(helium_cfg, adaptive_cfg=adaptive_heliox_cfg)
        self.out_cfg = out_cfg

        self.root = Path(out_cfg.output_dir)
        self.ordinary_root = self.root / out_cfg.ordinary_dir
        self.helium_root = self.root / out_cfg.helium_dir
        ensure_dir(self.root)
        ensure_dir(self.ordinary_root)
        ensure_dir(self.helium_root)

        if adaptive_heliox_cfg and adaptive_heliox_cfg.enable:
            profile = self.helium.build_adaptive_profile(adaptive_heliox_cfg.reference_jsonl)
            if profile is not None:
                profile_out = adaptive_heliox_cfg.profile_out
                if not profile_out:
                    profile_out = str(self.root / "adaptive_heliox_profile.json")
                ensure_dir(Path(profile_out).parent)
                with open(profile_out, "w", encoding="utf-8") as f:
                    json.dump(profile, f, ensure_ascii=False, indent=2)
                print(f"[adaptive-heliox] profile saved to: {profile_out}")

    def augment_texts(self, texts: List[str], meta_rows: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        all_rows: List[Dict[str, Any]] = []
        for i, text in enumerate(texts):
            auged = self.augmentor.augment_one(text)
            base_meta = meta_rows[i] if meta_rows is not None else {}
            for j, item in enumerate(auged):
                parent = dict(base_meta)
                parent.setdefault("dataset_id", "unassigned_text")
                parent.setdefault("id", f"text_{i:06d}")
                row = derived_record(parent, "text_" + item["method"], {"variant_index": j}, item["aug_text"])
                row.update(source_text=item["source_text"], text=item["aug_text"],
                           augment_method=item["method"], review_status="pending",
                           written_text=item["aug_text"], tts_text=item["aug_text"],
                           asr_label=item["aug_text"], text_version=1)
                for key in ["audio", "ordinary_wav", "helium_wav", "deepsea_wav"]:
                    row.pop(key, None)
                all_rows.append(row)

        if self.out_cfg.save_intermediate_texts:
            path = self.root / self.out_cfg.augmented_texts_name
            with open(path, "w", encoding="utf-8") as f:
                for row in all_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return all_rows

    def synthesize_and_transform_one(self, row: Dict[str, Any]) -> Dict[str, Any]:
        uid = row["uid"]
        text = row["text"]
        basename = f"{uid}_{safe_name(text)}"
        ordinary_wav = str(self.ordinary_root / f"{basename}.wav")
        helium_wav = str(self.helium_root / f"{basename}.wav")

        # 1) CosyVoice 生成普通中文语音
        self.tts.synthesize(text, ordinary_wav)

        # 2) 氦氧风格变换
        wav, sr = read_audio(ordinary_wav, target_sr=self.helium.cfg.sample_rate)
        helium_wav_arr, helium_params = self.helium.transform(
            wav, sr, row_meta=row, return_params=True
        )
        write_audio(helium_wav, helium_wav_arr, self.helium.cfg.sample_rate)

        out = derived_record(row, "tts_heliox_candidate", helium_params)
        out.update({
            "audio": helium_wav,
            "audio_sha256": file_sha256(helium_wav),
            "ordinary_wav": ordinary_wav,
            "helium_wav": helium_wav,
            "sample_rate": self.helium.cfg.sample_rate,
            "helium_transform": helium_params,
        })
        return out

    def build(self, texts: List[str], meta_rows: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        aug_rows = self.augment_texts(texts, meta_rows=meta_rows)
        results: List[Dict[str, Any]] = []
        manifest_path = self.root / self.out_cfg.manifest_name
        with open(manifest_path, "w", encoding="utf-8") as fout:
            for idx, row in enumerate(aug_rows):
                rec = self.synthesize_and_transform_one(row)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                results.append(rec)
                print(f"[{idx+1}/{len(aug_rows)}] done: {rec['uid']} -> {rec['helium_wav']}")
        return results


# ============================================================
# 命令行
# ============================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="文本扩增 + CosyVoice + 氦氧风格变换 数据生成脚本")
    # 输入
    p.add_argument("--input_txt", type=str, default="")
    p.add_argument("--input_jsonl", type=str, default="")
    p.add_argument("--text_key", type=str, default="text")
    p.add_argument("--seed", type=int, default=1234)

    # 扩增
    p.add_argument("--max_aug_per_text", type=int, default=6)
    p.add_argument("--disable_random_replace", action="store_true")
    p.add_argument("--disable_synonym_replace", action="store_true")
    p.add_argument("--disable_template_expand", action="store_true")

    # CosyVoice
    p.add_argument("--cosyvoice_mode", type=str, default="subprocess", choices=["python_api", "subprocess", "http"])
    p.add_argument("--cosyvoice_model_dir", type=str, default="")
    p.add_argument("--cosyvoice_repo_dir", type=str, default="")
    p.add_argument("--cosyvoice_sample_rate", type=int, default=22050)
    p.add_argument("--cosyvoice_instruct_mode", action="store_true")
    p.add_argument("--cosyvoice_sft_spk_id", type=str, default="")
    p.add_argument("--cosyvoice_prompt_wav", type=str, default="")
    p.add_argument("--cosyvoice_prompt_text", type=str, default="")
    p.add_argument("--cosyvoice_instruct_text", type=str, default="")
    p.add_argument("--cosyvoice_subprocess_cmd_template", type=str,
                   default='python inference.py --text "{text}" --output "{output_wav}" {extra_args}')
    p.add_argument("--cosyvoice_extra_args", type=str, default="")
    p.add_argument("--cosyvoice_base_url", type=str, default="http://127.0.0.1:50000/infer")
    p.add_argument("--cosyvoice_disable_text_frontend", action="store_true",
                   help="禁用 CosyVoice text_frontend；默认启用以提升中文文本一致性")
    p.add_argument("--cosyvoice_disable_chunk_long_text", action="store_true",
                   help="禁用长句分段生成；默认启用以降低 zero-shot 语义跑偏")
    p.add_argument("--cosyvoice_chunk_max_chars", type=int, default=24,
                   help="长句分段时每段最大字符数")

    # 氦氧风格变换
    p.add_argument("--helium_sample_rate", type=int, default=22050)
    p.add_argument("--formant_shift_ratio", type=float, default=1.35)
    p.add_argument("--hf_tilt_db_per_oct", type=float, default=-2.0)
    p.add_argument("--add_breath_noise", action="store_true")
    p.add_argument("--breath_noise_level", type=float, default=0.002)
    p.add_argument("--enable_adaptive_heliox", action="store_true")
    p.add_argument("--adaptive_ref_jsonl", type=str, default="")
    p.add_argument("--adaptive_group_field", type=str, default="depth_m")
    p.add_argument("--adaptive_max_ref_samples", type=int, default=0)
    p.add_argument("--adaptive_strength", type=float, default=1.0)
    p.add_argument("--adaptive_auto_breath_noise", action="store_true")
    p.add_argument("--adaptive_profile_out", type=str, default="")

    # 输出
    p.add_argument("--output_dir", type=str, default="./augmented_corpus")
    p.add_argument("--force_no_librosa", action="store_true")
    return p


def _historical_main() -> None:
    global librosa
    args = build_parser().parse_args()
    if args.force_no_librosa:
        librosa = None
    set_seed(args.seed)

    if not args.input_txt and not args.input_jsonl:
        raise ValueError("至少提供 --input_txt 或 --input_jsonl 其中之一")

    texts: List[str]
    meta_rows: Optional[List[Dict[str, Any]]] = None
    if args.input_txt:
        texts = read_texts_from_txt(args.input_txt)
    else:
        rows = read_texts_from_jsonl(args.input_jsonl, text_key=args.text_key)
        texts = [x["_text"] for x in rows]
        meta_rows = rows

    aug_cfg = AugmentConfig(
        seed=args.seed,
        max_aug_per_text=args.max_aug_per_text,
        enable_random_replace=not args.disable_random_replace,
        enable_synonym_replace=not args.disable_synonym_replace,
        enable_template_expand=not args.disable_template_expand,
    )
    cosy_cfg = CosyVoiceConfig(
        mode=args.cosyvoice_mode,
        sample_rate=args.cosyvoice_sample_rate,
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
    helium_cfg = HeliumStyleConfig(
        sample_rate=args.helium_sample_rate,
        formant_shift_ratio=args.formant_shift_ratio,
        hf_tilt_db_per_oct=args.hf_tilt_db_per_oct,
        add_breath_noise=args.add_breath_noise,
        breath_noise_level=args.breath_noise_level,
    )
    adaptive_ref_jsonl = args.adaptive_ref_jsonl
    if args.enable_adaptive_heliox and not adaptive_ref_jsonl:
        adaptive_ref_jsonl = args.input_jsonl
    adaptive_heliox_cfg = AdaptiveHelioxConfig(
        enable=args.enable_adaptive_heliox,
        reference_jsonl=adaptive_ref_jsonl,
        group_field=args.adaptive_group_field,
        max_ref_samples=args.adaptive_max_ref_samples,
        strength=args.adaptive_strength,
        auto_breath_noise=args.adaptive_auto_breath_noise,
        profile_out=args.adaptive_profile_out,
    )
    out_cfg = OutputConfig(output_dir=args.output_dir)

    if adaptive_heliox_cfg.enable and not adaptive_heliox_cfg.reference_jsonl:
        raise ValueError("启用 --enable_adaptive_heliox 时，需提供 --adaptive_ref_jsonl 或 --input_jsonl")

    builder = CorpusBuilder(aug_cfg, cosy_cfg, helium_cfg, adaptive_heliox_cfg, out_cfg)
    results = builder.build(texts, meta_rows=meta_rows)

    summary = {
        "num_source_texts": len(texts),
        "num_generated_records": len(results),
        "manifest": str(Path(args.output_dir) / out_cfg.manifest_name),
        "ordinary_dir": str(Path(args.output_dir) / out_cfg.ordinary_dir),
        "helium_dir": str(Path(args.output_dir) / out_cfg.helium_dir),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    raise SystemExit("legacy generation CLI retired: training authorization, text review and calibration must be integrated before A/B generation.")


if __name__ == "__main__":
    main()
