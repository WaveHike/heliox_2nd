#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
低资源 ASR 文本扩增项目代码（可运行版）
====================================================
用途：
1. 从 txt / jsonl 读取原始文本；
2. 实现三类文本扩增策略：
   - 【模块1】Random Replacement（随机替换）
   - 【模块2】Gloss / Synonym Replacement（术语/同义替换）
   - 【模块3】LLM-based Generation（大模型生成，支持 DeepSeek/OpenAI 兼容接口）
3. 输出扩增后的 jsonl，便于后续接 TTS / CosyVoice / ASR 训练；
4. 额外输出统计报告与去重结果。

说明：
- 这不是论文作者“官方仓库逐行复现版”，而是按论文思路整理出的“工程可运行版”。
- 对中文场景做了适配，尤其适合你现在的“中文氦语音 / 小样本 ASR / 文本先扩增再合成语音”的路线。
- 如果后续你要接 CosyVoice、传统氦氧风格变换模块、STAR 自训练，我可以再继续帮你补。

依赖：
    pip install pyyaml regex

可选依赖（开启 LLM 生成时）：
    pip install openai

输入支持：
1) 纯文本文件：每行一条文本
2) jsonl 文件：默认读取 text 字段

输出：
- augmented.jsonl        扩增文本主文件
- augmented_dedup.jsonl  去重后的文本
- report.json            统计信息

示例：
    python text_augmentation_project.py \
        --input_texts ./texts.txt \
        --output_dir ./aug_out \
        --methods random synonym template

    python text_augmentation_project.py \
        --input_jsonl ./train.jsonl \
        --text_key text \
        --output_dir ./aug_out \
        --methods random synonym llm \
        --enable_llm \
        --llm_model deepseek-chat
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import regex as re2
except Exception:
    re2 = re

# =========================
# 【模块0】全局配置
# =========================

@dataclass
class IOConfig:
    input_texts: str = ""
    input_jsonl: str = ""
    text_key: str = "text"
    output_dir: str = "./aug_out"
    seed: int = 1234


@dataclass
class AugmentConfig:
    methods: List[str] = None
    max_aug_per_text: int = 12
    min_len: int = 1
    max_len: int = 120
    dedup_normalize: bool = True
    keep_source: bool = True

    # random replacement
    random_replace_prob: float = 0.25
    random_max_replace_num: int = 2

    # synonym / gloss replacement
    synonym_max_replace_num: int = 3

    # template
    enable_template: bool = True

    # llm generation
    enable_llm: bool = False
    llm_model: str = "deepseek-chat"
    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str = ""
    llm_temperature: float = 0.7
    llm_max_new_per_text: int = 3
    llm_timeout: int = 60
    llm_context_hint: str = (
        "这是中文低资源语音识别数据扩增任务。请保留口语风格，"
        "尽量生成短句、命令句、状态句、数字表达句，不要写长篇描述。"
    )


# =========================
# 【模块1】基础工具
# =========================

def set_seed(seed: int) -> None:
    random.seed(seed)


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", "", text)
    text = text.replace("，", ",").replace("。", ".")
    text = text.replace("？", "?").replace("！", "!")
    return text


def read_texts_from_txt(path: str) -> List[Dict[str, Any]]:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            t = line.strip()
            if not t:
                continue
            samples.append({"id": f"txt_{idx:06d}", "text": t})
    return samples


def read_texts_from_jsonl(path: str, text_key: str) -> List[Dict[str, Any]]:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = str(obj.get(text_key, "")).strip()
            if not text:
                continue
            sid = obj.get("id", f"jsonl_{idx:06d}")
            samples.append({"id": sid, "text": text, "meta": obj})
    return samples


def write_jsonl(path: str | Path, items: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def split_cn_tokens(text: str) -> List[str]:
    """
    简易中文切分：
    - 连续数字
    - 连续英文字母
    - 连续中文词块（按常见命令/术语优先匹配）
    - 单字兜底
    这里不依赖 jieba，保证脚本干净可运行。
    """
    user_phrases = sorted(DEFAULT_MULTIWORD_TERMS, key=len, reverse=True)
    tokens = []
    i = 0
    while i < len(text):
        matched = False
        for p in user_phrases:
            if text.startswith(p, i):
                tokens.append(p)
                i += len(p)
                matched = True
                break
        if matched:
            continue

        ch = text[i]
        if ch.isspace():
            i += 1
            continue

        m_num = re.match(r"\d+(?:\.\d+)?", text[i:])
        if m_num:
            tok = m_num.group(0)
            tokens.append(tok)
            i += len(tok)
            continue

        m_en = re.match(r"[A-Za-z]+", text[i:])
        if m_en:
            tok = m_en.group(0)
            tokens.append(tok)
            i += len(tok)
            continue

        tokens.append(ch)
        i += 1
    return tokens


def join_cn_tokens(tokens: List[str]) -> str:
    return "".join(tokens)


def is_valid_text(text: str, min_len: int, max_len: int) -> bool:
    if not text:
        return False
    t = normalize_text(text)
    if len(t) < min_len or len(t) > max_len:
        return False
    return True


# =========================
# 【模块2】词表 / 模板 / 术语资源
# =========================
# 你后续可以把这部分替换成自己的高频口令、设备名、深度表达集合。

DEFAULT_MULTIWORD_TERMS = [
    "开始上浮", "停止上浮", "开始下潜", "停止下潜", "继续作业", "结束作业",
    "报告深度", "报告压力", "报告状态", "通信正常", "通信异常", "供气正常",
    "供气异常", "减压停留", "设备正常", "设备异常", "当前深度", "当前压力",
    "氧气", "氦氧", "氦氧混合气", "饱和潜水", "潜水钟", "面罩", "供气系统",
    "生命支持系统", "上浮", "下潜", "减压", "稳压", "气压", "深度", "米", "米每秒",
]

DEFAULT_SYNONYM_MAP = {
    "开始": ["启动", "开始执行", "立刻开始"],
    "停止": ["终止", "停止执行", "立即停止"],
    "上浮": ["上升", "向上移动", "向上返回"],
    "下潜": ["下降", "向下移动", "继续下潜"],
    "报告": ["汇报", "反馈", "说明"],
    "正常": ["良好", "稳定", "无异常"],
    "异常": ["故障", "不正常", "异常情况"],
    "通信": ["通话", "联络", "通讯"],
    "压力": ["压强", "气压"],
    "深度": ["水深", "当前深度"],
    "设备": ["装置", "系统", "仪器"],
    "供气": ["供气系统", "气源供应"],
    "减压": ["减压停留", "减压阶段"],
    "返回": ["回到", "返航", "返回原位"],
    "检查": ["核查", "确认", "查看"],
    "继续": ["持续", "接着", "继续执行"],
    "等待": ["稍等", "暂缓", "原地等待"],
    "确认": ["核实", "确认一下", "再次确认"],
}

DEFAULT_TEMPLATE_LIST = [
    "请{text}",
    "现在{text}",
    "收到后立即{text}",
    "请确认后{text}",
    "当前指令：{text}",
    "请重复一次：{text}",
    "报告一下{text}",
    "保持稳定，{text}",
]

DEFAULT_NUMBER_PATTERNS = [
    "深度{num}米",
    "当前深度{num}米",
    "深度{num}",
    "压力{num}",
    "当前压力{num}",
    "氧气{num}",
]

REPLACEMENT_POOL = [
    "开始", "停止", "上浮", "下潜", "报告", "确认", "正常", "异常", "通信", "设备",
    "供气", "减压", "检查", "等待", "继续", "当前", "深度", "压力", "状态", "完成",
]


# =========================
# 【模块3】三类文本扩增器
# =========================

class RandomReplacementAugmentor:
    def __init__(self, cfg: AugmentConfig):
        self.cfg = cfg

    def augment(self, text: str) -> List[str]:
        tokens = split_cn_tokens(text)
        if not tokens:
            return []
        out = []
        for _ in range(self.cfg.max_aug_per_text):
            new_tokens = tokens[:]
            candidate_positions = [i for i, tok in enumerate(new_tokens) if tok not in [",", ".", "?", "!"]]
            if not candidate_positions:
                continue
            replace_num = min(
                max(1, int(len(candidate_positions) * self.cfg.random_replace_prob)),
                self.cfg.random_max_replace_num,
                len(candidate_positions),
            )
            chosen = random.sample(candidate_positions, replace_num)
            for pos in chosen:
                new_tokens[pos] = random.choice(REPLACEMENT_POOL)
            out.append(join_cn_tokens(new_tokens))
        return out


class SynonymGlossAugmentor:
    def __init__(self, cfg: AugmentConfig, synonym_map: Dict[str, List[str]]):
        self.cfg = cfg
        self.synonym_map = synonym_map

    def augment(self, text: str) -> List[str]:
        out = []
        for src, tgts in self.synonym_map.items():
            if src in text:
                for tgt in tgts:
                    out.append(text.replace(src, tgt))
        # 限制单条最多替换次数
        uniq = []
        seen = set()
        for x in out:
            nx = normalize_text(x)
            if nx not in seen:
                seen.add(nx)
                uniq.append(x)
        return uniq[: max(1, self.cfg.synonym_max_replace_num * 2)]


class TemplateAugmentor:
    def __init__(self, cfg: AugmentConfig):
        self.cfg = cfg

    def augment(self, text: str) -> List[str]:
        out = []
        if self.cfg.enable_template:
            for tpl in DEFAULT_TEMPLATE_LIST:
                out.append(tpl.format(text=text))
        nums = re.findall(r"\d+(?:\.\d+)?", text)
        for num in nums:
            for pat in DEFAULT_NUMBER_PATTERNS:
                out.append(pat.format(num=num))
        return out


# =========================
# 【模块4】LLM 扩增器（DeepSeek/OpenAI兼容）
# =========================

class LLMAugmentor:
    def __init__(self, cfg: AugmentConfig):
        self.cfg = cfg
        self.client = None
        if cfg.enable_llm:
            self._init_client()

    def _init_client(self) -> None:
        try:
            from openai import OpenAI
            api_key = self.cfg.llm_api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
            if not api_key:
                raise RuntimeError("未检测到 LLM API Key。请设置 --llm_api_key 或环境变量 DEEPSEEK_API_KEY。")
            self.client = OpenAI(api_key=api_key, base_url=self.cfg.llm_base_url)
        except Exception as e:
            raise RuntimeError(f"LLM 客户端初始化失败：{e}")

    def _build_prompt(self, text: str) -> str:
        return (
            f"{self.cfg.llm_context_hint}\n"
            "请基于下面的原句，生成若干条适合低资源中文ASR训练的数据增强文本。要求：\n"
            "1. 保持口语风格；\n"
            "2. 尽量与原句语义相关，但允许轻微改写；\n"
            "3. 多生成命令句、状态句、数字表达句；\n"
            "4. 不要输出解释；\n"
            "5. 只输出 JSON 数组，每个元素是一条新句子。\n"
            f"原句：{text}"
        )

    def augment(self, text: str) -> List[str]:
        if self.client is None:
            return []
        prompt = self._build_prompt(text)
        try:
            resp = self.client.chat.completions.create(
                model=self.cfg.llm_model,
                temperature=self.cfg.llm_temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": "你是一个低资源ASR数据增强助手。"},
                    {"role": "user", "content": prompt},
                ],
                timeout=self.cfg.llm_timeout,
            )
            content = resp.choices[0].message.content
            data = json.loads(content)
            if isinstance(data, dict):
                if "items" in data and isinstance(data["items"], list):
                    arr = data["items"]
                elif "texts" in data and isinstance(data["texts"], list):
                    arr = data["texts"]
                else:
                    arr = []
            elif isinstance(data, list):
                arr = data
            else:
                arr = []
            out = [str(x).strip() for x in arr if str(x).strip()]
            return out[: self.cfg.llm_max_new_per_text]
        except Exception:
            return []


# =========================
# 【模块5】项目主逻辑
# =========================

class TextAugmentationProject:
    def __init__(self, io_cfg: IOConfig, aug_cfg: AugmentConfig):
        self.io_cfg = io_cfg
        self.aug_cfg = aug_cfg
        ensure_dir(io_cfg.output_dir)

        self.random_aug = RandomReplacementAugmentor(aug_cfg)
        self.syn_aug = SynonymGlossAugmentor(aug_cfg, DEFAULT_SYNONYM_MAP)
        self.template_aug = TemplateAugmentor(aug_cfg)
        self.llm_aug = LLMAugmentor(aug_cfg) if aug_cfg.enable_llm else None

        self.method2fn = {
            "random": self.random_aug.augment,
            "synonym": self.syn_aug.augment,
            "gloss": self.syn_aug.augment,
            "template": self.template_aug.augment,
        }
        if self.llm_aug is not None:
            self.method2fn["llm"] = self.llm_aug.augment

    def load_inputs(self) -> List[Dict[str, Any]]:
        if self.io_cfg.input_texts:
            return read_texts_from_txt(self.io_cfg.input_texts)
        if self.io_cfg.input_jsonl:
            return read_texts_from_jsonl(self.io_cfg.input_jsonl, self.io_cfg.text_key)
        raise ValueError("请提供 --input_texts 或 --input_jsonl")

    def augment_one(self, sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        sid = sample["id"]
        text = str(sample["text"])
        results = []

        if self.aug_cfg.keep_source:
            results.append({
                "id": sid,
                "source_id": sid,
                "source_text": text,
                "aug_text": text,
                "method": "source",
            })

        for method in self.aug_cfg.methods:
            fn = self.method2fn.get(method)
            if fn is None:
                continue
            try:
                cands = fn(text)
            except Exception:
                cands = []

            for idx, cand in enumerate(cands):
                if not is_valid_text(cand, self.aug_cfg.min_len, self.aug_cfg.max_len):
                    continue
                results.append({
                    "id": f"{sid}_{method}_{idx:03d}",
                    "source_id": sid,
                    "source_text": text,
                    "aug_text": cand,
                    "method": method,
                })
        return results

    def dedup_items(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        out = []
        for item in items:
            key = normalize_text(item["aug_text"]) if self.aug_cfg.dedup_normalize else item["aug_text"]
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
        return out

    def run(self) -> Dict[str, Any]:
        samples = self.load_inputs()
        all_items = []
        for sample in samples:
            all_items.extend(self.augment_one(sample))

        dedup_items = self.dedup_items(all_items)

        out_dir = Path(self.io_cfg.output_dir)
        raw_path = out_dir / "augmented.jsonl"
        dedup_path = out_dir / "augmented_dedup.jsonl"
        report_path = out_dir / "report.json"

        write_jsonl(raw_path, all_items)
        write_jsonl(dedup_path, dedup_items)

        method_counter = Counter([x["method"] for x in all_items])
        dedup_method_counter = Counter([x["method"] for x in dedup_items])
        source2count = defaultdict(int)
        for x in dedup_items:
            source2count[x["source_id"]] += 1

        report = {
            "input_samples": len(samples),
            "raw_augmented_samples": len(all_items),
            "dedup_augmented_samples": len(dedup_items),
            "methods": self.aug_cfg.methods,
            "raw_method_distribution": dict(method_counter),
            "dedup_method_distribution": dict(dedup_method_counter),
            "avg_aug_per_source_after_dedup": round(sum(source2count.values()) / max(1, len(source2count)), 4),
            "output_files": {
                "augmented_jsonl": str(raw_path),
                "augmented_dedup_jsonl": str(dedup_path),
                "report_json": str(report_path),
            },
            "io_config": asdict(self.io_cfg),
            "augment_config": asdict(self.aug_cfg),
        }

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return report


# =========================
# 【模块6】命令行入口
# =========================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="低资源 ASR 文本扩增项目代码（中文适配版）")

    parser.add_argument("--input_texts", type=str, default="", help="txt 文件，每行一条文本")
    parser.add_argument("--input_jsonl", type=str, default="", help="jsonl 文件")
    parser.add_argument("--text_key", type=str, default="text", help="jsonl 中的文本字段名")
    parser.add_argument("--output_dir", type=str, default="./aug_out")
    parser.add_argument("--seed", type=int, default=1234)

    parser.add_argument(
        "--methods",
        nargs="+",
        default=["random", "synonym", "template"],
        choices=["random", "synonym", "gloss", "template", "llm"],
        help="要启用的扩增方法"
    )
    parser.add_argument("--max_aug_per_text", type=int, default=12)
    parser.add_argument("--min_len", type=int, default=1)
    parser.add_argument("--max_len", type=int, default=120)
    parser.add_argument("--no_keep_source", action="store_true")

    parser.add_argument("--random_replace_prob", type=float, default=0.25)
    parser.add_argument("--random_max_replace_num", type=int, default=2)
    parser.add_argument("--synonym_max_replace_num", type=int, default=3)

    parser.add_argument("--enable_llm", action="store_true")
    parser.add_argument("--llm_model", type=str, default="deepseek-chat")
    parser.add_argument("--llm_base_url", type=str, default="https://api.deepseek.com")
    parser.add_argument("--llm_api_key", type=str, default="")
    parser.add_argument("--llm_temperature", type=float, default=0.7)
    parser.add_argument("--llm_max_new_per_text", type=int, default=3)
    parser.add_argument("--llm_timeout", type=int, default=60)
    parser.add_argument("--llm_context_hint", type=str, default=(
        "这是中文低资源语音识别数据扩增任务，请优先生成潜水口令、状态反馈、数字表达、简短命令句。"
    ))

    return parser.parse_args()


def _historical_main() -> None:
    args = parse_args()
    set_seed(args.seed)

    io_cfg = IOConfig(
        input_texts=args.input_texts,
        input_jsonl=args.input_jsonl,
        text_key=args.text_key,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    aug_cfg = AugmentConfig(
        methods=args.methods,
        max_aug_per_text=args.max_aug_per_text,
        min_len=args.min_len,
        max_len=args.max_len,
        keep_source=not args.no_keep_source,
        random_replace_prob=args.random_replace_prob,
        random_max_replace_num=args.random_max_replace_num,
        synonym_max_replace_num=args.synonym_max_replace_num,
        enable_llm=args.enable_llm,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        llm_api_key=args.llm_api_key,
        llm_temperature=args.llm_temperature,
        llm_max_new_per_text=args.llm_max_new_per_text,
        llm_timeout=args.llm_timeout,
        llm_context_hint=args.llm_context_hint,
    )

    project = TextAugmentationProject(io_cfg, aug_cfg)
    report = project.run()
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    raise SystemExit("legacy text generation CLI retired: approved training text and independent review must be integrated before generation.")


if __name__ == "__main__":
    main()
