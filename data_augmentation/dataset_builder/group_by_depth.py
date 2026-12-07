#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from dataset_builder.contracts import new_output_dir
from dataset_builder.export_layout import infer_depth_name
from collections import defaultdict
from typing import Any, Dict, List


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def depth_sort_key(depth_name: str) -> int:
    name = str(depth_name).strip().lower()
    if name.endswith("m"):
        name = name[:-1]
    return int(name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regroup existing heliox hybrid split manifests by depth, preserving train/val/test tags.",
    )
    parser.add_argument("--input_dir", required=True, help="Existing split directory, e.g. hybrid_split_no_prior")
    parser.add_argument("--output_dir", required=True, help="Output directory grouped by depth")
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)

    split_files = {
        "train": os.path.join(input_dir, "heliox_all_hybrid_train.jsonl"),
        "val": os.path.join(input_dir, "heliox_all_hybrid_val.jsonl"),
        "test": os.path.join(input_dir, "heliox_all_hybrid_test.jsonl"),
    }
    for split_name, path in split_files.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{split_name} manifest not found: {path}")

    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    summary: Dict[str, Dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0, "all": 0})

    for split_name, path in split_files.items():
        for row in read_jsonl(path):
            depth_name = infer_depth_name(row)
            if row.get("split") not in (None, split_name):
                raise ValueError("Existing row split conflicts with its input manifest; no reassignment")
            if not depth_name:
                raise ValueError(f"Missing depth_name in row from {path}: {row}")
            grouped[depth_name][split_name].append(row)
            grouped[depth_name]["all"].append(row)
            summary[depth_name][split_name] += 1
            summary[depth_name]["all"] += 1

    new_output_dir(output_dir, [input_dir])

    for depth_name in sorted(grouped.keys(), key=depth_sort_key):
        depth_dir = os.path.join(output_dir, depth_name)
        os.makedirs(depth_dir, exist_ok=True)
        write_jsonl(os.path.join(depth_dir, "train.jsonl"), grouped[depth_name]["train"])
        write_jsonl(os.path.join(depth_dir, "val.jsonl"), grouped[depth_name]["val"])
        write_jsonl(os.path.join(depth_dir, "test.jsonl"), grouped[depth_name]["test"])
        write_jsonl(os.path.join(depth_dir, "all.jsonl"), grouped[depth_name]["all"])

    summary_obj = {
        "source_dir": input_dir,
        "output_dir": output_dir,
        "description": (
            "This directory regroups the existing speaker-based hybrid split by depth_name. "
            "Original split tags are preserved; no new train/val/test partition rule is introduced."
        ),
        "depths": {
            depth_name: summary[depth_name]
            for depth_name in sorted(summary.keys(), key=depth_sort_key)
        },
    }
    with open(os.path.join(output_dir, "depth_group_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_obj, f, ensure_ascii=False, indent=2)

    readme = """按深度重组说明

该目录是从原始 hybrid_split_no_prior 重新整理而来：
- 原始 train/val/test 划分规则保持不变
- 这里只是把样本按 depth_name 分组到不同子目录

目录结构示例：
- 12m/train.jsonl
- 12m/val.jsonl
- 12m/test.jsonl
- 12m/all.jsonl

如果后续你需要“重新按深度留出 train/val/test”，那是另一种划分任务，不等同于这里的按深度重组。
"""
    with open(os.path.join(output_dir, "README_by_depth.txt"), "w", encoding="utf-8") as f:
        f.write(readme)

    print(f"[OK] regrouped by depth -> {output_dir}")
    for depth_name in sorted(summary.keys(), key=depth_sort_key):
        stats = summary[depth_name]
        print(
            f"{depth_name}: train={stats['train']} val={stats['val']} "
            f"test={stats['test']} all={stats['all']}"
        )


if __name__ == "__main__":
    main()
