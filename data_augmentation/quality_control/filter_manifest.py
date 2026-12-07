#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filter merged (orig + augmented) train manifest with lightweight quality checks.

Design goals:
1) Keep all valid original rows by default.
2) Filter augmented rows using proxy quality rules:
   - audio exists and readable
   - duration range
   - seconds-per-char (spc) within range derived from original rows
   - duration ratio to original row with same source id
3) Limit augmented samples per source id to reduce domain-drift overfitting.
4) Output filtered train jsonl + summary json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import soundfile as sf
from dataset_builder.contracts import is_augmented
from data_preparation.inventory_batches import _measure


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_duration_sec(audio_path: str) -> float:
    # Reuse the accepted RIFF+full-decode check; do not run corpus inventory.
    return _measure(audio_path)['duration_sec']


def quantile(a: List[float], q: float, fallback: float) -> float:
    if not a:
        return float(fallback)
    return float(np.quantile(np.asarray(a, dtype=np.float64), q))


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def derive_source_key_candidates(raw_key: str) -> List[str]:
    """Return candidate source ids for augmented rows with suffix patterns."""
    key = str(raw_key or "").strip()
    if not key:
        return []
    cands = [key]
    split_markers = [
        "__synonym_-__",
        "__template_cmd__",
        "__paraphrase_-__",
        "__rewrite_-__",
    ]
    for m in split_markers:
        if m in key:
            cands.append(key.split(m, 1)[0])
    uniq: List[str] = []
    seen = set()
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


@dataclass
class RowFeat:
    idx: int
    row: Dict[str, Any]
    source_key: str
    duration_sec: float
    text_chars: int
    sec_per_char: float
    dur_ratio_to_orig: float
    score: float


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Filter augmented train manifest by proxy quality rules.")
    p.add_argument("--input_merged_jsonl", type=str, required=True)
    p.add_argument("--output_train_jsonl", type=str, required=True)
    p.add_argument("--output_summary_json", type=str, required=True)
    p.add_argument("--audio_key", type=str, default="audio")
    p.add_argument("--text_key", type=str, default="text")
    p.add_argument("--source_key", type=str, default="id", help="Group key for orig<->aug mapping, usually id")
    p.add_argument("--merge_source_key", type=str, default="merge_source")
    p.add_argument("--orig_tag", type=str, default="orig")
    p.add_argument("--aug_tag", type=str, default="aug")

    p.add_argument("--min_audio_sec", type=float, default=0.8)
    p.add_argument("--max_audio_sec", type=float, default=35.0)
    p.add_argument("--dur_ratio_min", type=float, default=0.65)
    p.add_argument("--dur_ratio_max", type=float, default=1.45)

    p.add_argument("--spc_q_low", type=float, default=0.05)
    p.add_argument("--spc_q_high", type=float, default=0.95)
    p.add_argument("--spc_low_scale", type=float, default=0.75)
    p.add_argument("--spc_high_scale", type=float, default=1.35)

    p.add_argument(
        "--aug_per_source_cap",
        type=int,
        default=3,
        help="Max kept augmented rows per source_key. 0 means no cap.",
    )
    p.add_argument("--seed", type=int, default=1337)
    return p


def main() -> None:
    args = build_parser().parse_args()
    outputs = [Path(args.output_train_jsonl).resolve(), Path(args.output_summary_json).resolve()]
    if len(set(outputs)) != 2 or any(p.exists() for p in outputs):
        raise FileExistsError('Output files must be distinct and new')
    random.seed(args.seed)
    np.random.seed(args.seed)

    rows = read_jsonl(args.input_merged_jsonl)
    if not rows:
        raise RuntimeError(f"Empty input: {args.input_merged_jsonl}")

    cnt = Counter()
    reason_cnt = Counter()

    orig_rows: List[Dict[str, Any]] = []
    aug_rows: List[Dict[str, Any]] = []

    for r in rows:
        if is_augmented(r, args.merge_source_key, args.aug_tag):
            aug_rows.append(r)
        else:
            orig_rows.append(r)
    cnt["orig_rows_in"] = len(orig_rows)
    cnt["aug_rows_in"] = len(aug_rows)

    # -------- pass 1: validate original rows + collect reference stats --------
    orig_valid: List[RowFeat] = []
    orig_dur_by_key: Dict[str, float] = {}
    orig_dur_by_text_ctx: Dict[Tuple[str, str, str], Tuple[float, str]] = {}
    orig_spc_vals: List[float] = []

    for i, r in enumerate(orig_rows):
        audio = str(r.get(args.audio_key, "")).strip()
        text = str(r.get(args.text_key, "")).strip()
        key = (str(r.get("dataset_id", "legacy")), str(r.get(args.source_key, r.get("utt_id", f"orig_{i:06d}"))))

        if not audio or not Path(audio).is_file():
            reason_cnt["orig_missing_audio"] += 1
            continue
        if not text:
            reason_cnt["orig_empty_text"] += 1
            continue
        try:
            dur = get_duration_sec(audio)
        except Exception:
            reason_cnt["orig_unreadable_audio"] += 1
            continue

        chars = max(1, len(text))
        spc = float(dur) / float(chars)
        feat = RowFeat(
            idx=i,
            row=r,
            source_key=key,
            duration_sec=float(dur),
            text_chars=chars,
            sec_per_char=spc,
            dur_ratio_to_orig=1.0,
            score=0.0,
        )
        orig_valid.append(feat)
        # keep first one as reference; in current data there is one orig per source id.
        orig_dur_by_key.setdefault(key, float(dur))
        ctx = (
            str(r.get("dataset_id", "legacy")),
            str(text),
            str(r.get("speaker", "")),
            str(r.get("depth_name", "")),
        )
        orig_dur_by_text_ctx.setdefault(ctx, (float(dur), key))
        orig_spc_vals.append(spc)

    cnt["orig_rows_valid"] = len(orig_valid)

    if not orig_spc_vals:
        raise RuntimeError("No valid original rows after basic checks; cannot derive spc range.")

    spc_q_low = quantile(orig_spc_vals, args.spc_q_low, fallback=0.05)
    spc_q_high = quantile(orig_spc_vals, args.spc_q_high, fallback=0.30)
    spc_min = max(1e-6, spc_q_low * float(args.spc_low_scale))
    spc_max = max(spc_min + 1e-6, spc_q_high * float(args.spc_high_scale))
    spc_med = quantile(orig_spc_vals, 0.50, fallback=(spc_min + spc_max) / 2.0)

    # -------- pass 2: filter augmented rows --------
    aug_candidates_by_key: Dict[str, List[RowFeat]] = defaultdict(list)

    for i, r in enumerate(aug_rows):
        audio = str(r.get(args.audio_key, "")).strip()
        text = str(r.get(args.text_key, "")).strip()
        key = str(r.get('source_id') or r.get('parent_id') or r.get(args.source_key, r.get("utt_id", f"aug_{i:06d}")))

        if not audio or not Path(audio).is_file():
            reason_cnt["aug_missing_audio"] += 1
            continue
        if not text:
            reason_cnt["aug_empty_text"] += 1
            continue
        try:
            dur = get_duration_sec(audio)
        except Exception:
            reason_cnt["aug_unreadable_audio"] += 1
            continue

        if dur < args.min_audio_sec or dur > args.max_audio_sec:
            reason_cnt["aug_bad_duration"] += 1
            continue

        chars = max(1, len(text))
        spc = float(dur) / float(chars)
        if spc < spc_min or spc > spc_max:
            reason_cnt["aug_bad_spc"] += 1
            continue

        ref_dur = None
        resolved_group_key = None
        for candidate in derive_source_key_candidates(key):
            cand = (str(r.get("dataset_id", "legacy")), candidate)
            if cand in orig_dur_by_key:
                ref_dur = orig_dur_by_key[cand]
                resolved_group_key = cand
                break
        if ref_dur is None:
            ctx = (
                str(r.get("dataset_id", "legacy")),
                str(r.get("source_text", text)),
                str(r.get("speaker", "")),
                str(r.get("depth_name", "")),
            )
            ctx_ref = orig_dur_by_text_ctx.get(ctx, None)
            if ctx_ref is not None:
                ref_dur, resolved_group_key = ctx_ref
        if ref_dur is None:
            reason_cnt["aug_missing_orig_ref"] += 1
            continue
        ratio = float(dur) / max(float(ref_dur), 1e-8)
        if ratio < args.dur_ratio_min or ratio > args.dur_ratio_max:
            reason_cnt["aug_bad_dur_ratio"] += 1
            continue

        # Lower score => closer to original distribution.
        score = abs(math.log(max(ratio, 1e-8))) + abs(spc - spc_med) / max(spc_med, 1e-8)
        feat = RowFeat(
            idx=i,
            row=r,
            source_key=str(resolved_group_key or key),
            duration_sec=float(dur),
            text_chars=chars,
            sec_per_char=spc,
            dur_ratio_to_orig=ratio,
            score=float(score),
        )
        aug_candidates_by_key[feat.source_key].append(feat)

    # -------- pass 3: cap augmented rows per source key --------
    aug_selected: List[RowFeat] = []
    cap = int(args.aug_per_source_cap)
    for key, feats in aug_candidates_by_key.items():
        feats_sorted = sorted(feats, key=lambda x: (x.score, x.duration_sec, x.idx))
        if cap > 0:
            chosen = feats_sorted[:cap]
            dropped = max(0, len(feats_sorted) - cap)
            if dropped > 0:
                reason_cnt["aug_dropped_by_cap"] += dropped
        else:
            chosen = feats_sorted
        aug_selected.extend(chosen)

    cnt["aug_rows_kept"] = len(aug_selected)

    # -------- pass 4: merge + dedup --------
    final_rows: List[Dict[str, Any]] = []
    seen = set()

    def push_row(r: Dict[str, Any]) -> None:
        key = (str(r.get(args.audio_key, "")), str(r.get(args.text_key, "")))
        if key in seen:
            reason_cnt["dedup_dropped"] += 1
            return
        seen.add(key)
        final_rows.append(r)

    for feat in orig_valid:
        push_row(feat.row)
    for feat in aug_selected:
        push_row(feat.row)

    write_jsonl(args.output_train_jsonl, final_rows)

    speaker_dist = Counter(str(r.get("speaker", "unknown")) for r in final_rows)
    depth_dist = Counter(str(r.get("depth_name", "unknown")) for r in final_rows)

    summary = {
        "input_merged_jsonl": str(args.input_merged_jsonl),
        "output_train_jsonl": str(args.output_train_jsonl),
        "rows_input_total": len(rows),
        "rows_output_total": len(final_rows),
        "counts": dict(cnt),
        "reason_counts": dict(reason_cnt),
        "spc_range": {
            "q_low": float(spc_q_low),
            "q_high": float(spc_q_high),
            "spc_min": float(spc_min),
            "spc_max": float(spc_max),
            "spc_median": float(spc_med),
        },
        "duration_constraints": {
            "min_audio_sec": float(args.min_audio_sec),
            "max_audio_sec": float(args.max_audio_sec),
            "dur_ratio_min": float(args.dur_ratio_min),
            "dur_ratio_max": float(args.dur_ratio_max),
        },
        "aug_per_source_cap": int(args.aug_per_source_cap),
        "speaker_distribution": dict(sorted(speaker_dist.items(), key=lambda x: x[0])),
        "depth_distribution": dict(sorted(depth_dist.items(), key=lambda x: x[0])),
        "seed": int(args.seed),
    }

    out_summary = Path(args.output_summary_json)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
