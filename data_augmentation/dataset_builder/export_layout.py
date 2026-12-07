#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import math
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
from dataset_builder.contracts import new_output_dir


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_stem(text: Any, max_len: int = 96) -> str:
    s = str(text or "").strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^0-9A-Za-z_\-]+", "_", s)
    s = s.strip("_")
    if not s:
        s = "utt"
    return s[:max_len]


def infer_depth_name(row: Dict[str, Any]) -> str:
    target = row.get('depth_m_target', row.get('target_metadata', {}).get('depth_m'))
    if target is not None:
        f = float(target)
        if not math.isfinite(f) or f < 0:
            raise ValueError('Invalid target depth')
        return f'{f:g}m'
    depth_name = str(row.get("depth_name", "")).strip()
    if depth_name:
        if not re.fullmatch(r'\d+(?:\.\d+)?m', depth_name):
            raise ValueError('Unsafe/invalid depth_name')
        return depth_name
    depth_m = row.get("depth_m", None)
    if depth_m is not None:
        try:
            f = float(depth_m)
            if abs(f - round(f)) < 1e-6:
                return f"{int(round(f))}m"
            return f"{f:.1f}m"
        except Exception:
            pass
    return "unk_depth"


def infer_sentence_root(row: Dict[str, Any]) -> str:
    st = str(row.get("sentence_type", "")).strip().lower()
    if "long" in st:
        return "heliox_data_LongSentences"
    if "short" in st:
        return "heliox_data_ShortSentences"
    txt = str(row.get("text", ""))
    return "heliox_data_LongSentences" if len(txt) >= 30 else "heliox_data_ShortSentences"


def get_speaker_dir(row: Dict[str, Any]) -> str:
    spk = str(row.get("speaker_dir", "")).strip() or str(row.get("speaker", "")).strip()
    return safe_stem(spk or "unknown_spk", max_len=40)


def choose_audio_src(row: Dict[str, Any], audio_field: str) -> str:
    cand = str(row.get(audio_field, "")).strip()
    if cand:
        return cand
    for k in ("helium_wav", "ordinary_wav", "audio"):
        cand = str(row.get(k, "")).strip()
        if cand:
            return cand
    return ""


def make_base_stem(row: Dict[str, Any], idx: int) -> str:
    stem = safe_stem(row.get("wav_stem"), max_len=48) if row.get('wav_stem') else ''
    if not stem:
        stem = safe_stem(row.get("utt_id"), max_len=48) if row.get('utt_id') else ''
    if not stem:
        stem = safe_stem(row.get("uid"), max_len=48) if row.get('uid') else ''
    if not stem:
        stem = f"utt_{idx:06d}"
    return stem


def make_target_stem(row: Dict[str, Any], idx: int) -> str:
    base = make_base_stem(row, idx)
    method = safe_stem(row.get("augment_method", ""), max_len=36)
    uid = safe_stem(row.get("uid", f"u{idx:06d}"), max_len=40)
    if method in ("", "source"):
        return base
    return safe_stem(f"{base}__{method}__{uid}", max_len=110)


def link_or_copy(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    if mode == "symlink":
        try:
            rel = os.path.relpath(str(src), start=str(dst.parent))
            os.symlink(rel, str(dst))
            return
        except Exception:
            shutil.copy2(src, dst)
            return
    if mode == "hardlink":
        try:
            os.link(str(src), str(dst))
            return
        except Exception:
            shutil.copy2(src, dst)
            return
    raise ValueError(f"Unsupported copy mode: {mode}")


def main() -> None:
    p = argparse.ArgumentParser(description="Export generated manifest into heliox-style folder layout")
    p.add_argument("--input_manifest", type=str, required=True)
    p.add_argument("--output_root", type=str, required=True)
    p.add_argument("--audio_field", type=str, default="helium_wav")
    p.add_argument("--text_field", type=str, default="text")
    p.add_argument("--copy_mode", type=str, default="copy", choices=["hardlink", "symlink", "copy"])
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--write_split_manifests", action="store_true")
    args = p.parse_args()

    in_manifest = Path(args.input_manifest)
    if not in_manifest.is_file():
        raise FileNotFoundError(f"input manifest not found: {in_manifest}")

    if args.overwrite:
        raise ValueError('Historical output overwrite is no longer supported')
    out_root = new_output_dir(args.output_root, [in_manifest.parent])
    out_manifest = out_root / "layout_manifest.jsonl"

    used_stems: Dict[str, Set[str]] = {}
    out_rows: List[Dict[str, Any]] = []
    split_rows: Dict[str, List[Dict[str, Any]]] = {}
    num_total = 0
    num_ok = 0
    num_missing_audio = 0

    with open(in_manifest, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            num_total += 1
            row = json.loads(line)
            audio_src = Path(choose_audio_src(row, args.audio_field))
            if not audio_src.is_file():
                num_missing_audio += 1
                continue

            sentence_root = infer_sentence_root(row)
            depth_name = infer_depth_name(row)
            speaker_dir = get_speaker_dir(row)
            target_dir = out_root / sentence_root / depth_name / speaker_dir
            ensure_dir(target_dir)

            stem = make_target_stem(row, idx)
            dir_key = str(target_dir)
            used = used_stems.setdefault(dir_key, set())
            if stem in used or (target_dir / f"{stem}.wav").exists():
                n = 2
                stem2 = f"{stem}_{n}"
                while stem2 in used or (target_dir / f"{stem2}.wav").exists():
                    n += 1
                    stem2 = f"{stem}_{n}"
                stem = stem2
            used.add(stem)

            wav_dst = target_dir / f"{stem}.wav"
            txt_dst = target_dir / f"{stem}.txt"

            link_or_copy(audio_src, wav_dst, mode=args.copy_mode, overwrite=args.overwrite)
            text = str(row.get(args.text_field, row.get("text", "")))
            with open(txt_dst, "w", encoding="utf-8") as tf:
                tf.write(text.strip() + "\n")

            out_row = dict(row)
            out_row["audio"] = str(wav_dst)
            out_row["txt_path"] = str(txt_dst)
            out_row["id"] = row.get('id') or row.get('utt_id') or row.get('uid') or f"{depth_name}__{speaker_dir}__{stem}"
            out_row["utt_id"] = out_row["id"]
            out_row["speaker_dir"] = speaker_dir
            out_row["depth_name"] = depth_name
            out_row["wav_stem"] = stem
            out_row["source_generated_audio"] = str(audio_src)
            out_rows.append(out_row)
            split = str(out_row.get("split", "")).strip()
            if split:
                split_rows.setdefault(split, []).append(out_row)
            num_ok += 1

    with open(out_manifest, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    split_manifest_paths: Dict[str, str] = {}
    if args.write_split_manifests:
        for split, rows in split_rows.items():
            sp = out_root / f"layout_{safe_stem(split, 32)}.jsonl"
            with open(sp, "w", encoding="utf-8") as sf:
                for row in rows:
                    sf.write(json.dumps(row, ensure_ascii=False) + "\n")
            split_manifest_paths[split] = str(sp)

    summary = {
        "input_manifest": str(in_manifest),
        "output_root": str(out_root),
        "output_manifest": str(out_manifest),
        "copy_mode": args.copy_mode,
        "num_total_rows": num_total,
        "num_exported_rows": num_ok,
        "num_missing_audio_rows": num_missing_audio,
        "split_manifests": split_manifest_paths,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
