#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build visualization report for adaptive heliox profile.

Outputs:
1) adaptive_heliox_group_table.csv
2) adaptive_heliox_summary.json
3) adaptive_heliox_report.md
4) adaptive_heliox_mappings.png (if matplotlib is available)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataset_builder.contracts import new_output_dir
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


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


def _safe_key_float(group_key: str) -> Optional[float]:
    try:
        v = float(group_key)
        if math.isfinite(v):
            return v
    except Exception:
        return None
    return None


def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_manifest_group_counts(manifest_jsonl: str, group_field: str) -> Dict[str, int]:
    p = Path(manifest_jsonl)
    if not p.is_file():
        return {}

    counts: Dict[str, int] = {}
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue

            g = None
            helium_transform = obj.get("helium_transform", {})
            if isinstance(helium_transform, dict):
                g = helium_transform.get("group_key", None)
            if g in (None, ""):
                g = obj.get(group_field, None)
            if g in (None, ""):
                g = "__default__"
            g = str(g)
            counts[g] = counts.get(g, 0) + 1
    return counts


def flatten_groups(profile: Dict[str, Any], generated_counts: Dict[str, int]) -> List[Dict[str, Any]]:
    groups = profile.get("groups", {})
    rows: List[Dict[str, Any]] = []
    for group_key, item in groups.items():
        acoustic = item.get("acoustic_stats", {}) if isinstance(item, dict) else {}
        params = item.get("transform_params", {}) if isinstance(item, dict) else {}
        depth_mean = _to_float_or_none(item.get("depth_mean", None))
        group_key_float = _safe_key_float(group_key)
        sort_val = depth_mean if depth_mean is not None else group_key_float

        rows.append(
            {
                "group_key": str(group_key),
                "sort_value": sort_val,
                "depth_mean": depth_mean,
                "num_ref": int(item.get("num_ref", 0)),
                "generated_count": int(generated_counts.get(str(group_key), 0)),
                "formant_shift_ratio": float(params.get("formant_shift_ratio", math.nan)),
                "hf_tilt_db_per_oct": float(params.get("hf_tilt_db_per_oct", math.nan)),
                "add_breath_noise": bool(params.get("add_breath_noise", False)),
                "breath_noise_level": float(params.get("breath_noise_level", math.nan)),
                "hf_ratio_db": float(acoustic.get("hf_ratio_db", math.nan)),
                "zcr": float(acoustic.get("zcr", math.nan)),
                "centroid_hz": float(acoustic.get("centroid_hz", math.nan)),
                "hf_delta_db_vs_global": float(acoustic.get("hf_delta_db_vs_global", math.nan)),
                "zcr_delta_vs_global": float(acoustic.get("zcr_delta_vs_global", math.nan)),
            }
        )

    rows.sort(key=lambda x: (x["sort_value"] is None, x["sort_value"] if x["sort_value"] is not None else 0.0, x["group_key"]))
    return rows


def write_group_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "group_key",
        "depth_mean",
        "num_ref",
        "generated_count",
        "formant_shift_ratio",
        "hf_tilt_db_per_oct",
        "add_breath_noise",
        "breath_noise_level",
        "hf_ratio_db",
        "zcr",
        "centroid_hz",
        "hf_delta_db_vs_global",
        "zcr_delta_vs_global",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            out = {k: row.get(k) for k in fieldnames}
            w.writerow(out)


def build_summary(profile: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _mean(key: str) -> float:
        vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float)) and math.isfinite(float(r[key]))]
        if not vals:
            return math.nan
        return float(sum(vals) / len(vals))

    return {
        "enabled": bool(profile.get("enabled", False)),
        "reference_jsonl": profile.get("reference_jsonl", ""),
        "group_field": profile.get("group_field", ""),
        "num_ref_samples_used": int(profile.get("num_ref_samples_used", 0)),
        "num_groups": len(rows),
        "depth_range": profile.get("depth_range", {}),
        "strength": profile.get("strength", 0.0),
        "global_acoustic_stats": profile.get("global_acoustic_stats", {}),
        "means_across_groups": {
            "formant_shift_ratio": _mean("formant_shift_ratio"),
            "hf_tilt_db_per_oct": _mean("hf_tilt_db_per_oct"),
            "breath_noise_level": _mean("breath_noise_level"),
            "hf_ratio_db": _mean("hf_ratio_db"),
            "zcr": _mean("zcr"),
        },
    }


def write_markdown(path: str, summary: Dict[str, Any], rows: List[Dict[str, Any]], png_name: str) -> None:
    lines: List[str] = []
    lines.append("# Adaptive Heliox Report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- group_field: `{summary.get('group_field', '')}`")
    lines.append(f"- num_ref_samples_used: `{summary.get('num_ref_samples_used', 0)}`")
    lines.append(f"- num_groups: `{summary.get('num_groups', 0)}`")
    lines.append(f"- strength: `{summary.get('strength', 0.0)}`")
    depth_range = summary.get("depth_range", {})
    lines.append(f"- depth_range: `{depth_range}`")
    lines.append("")
    lines.append("## Mapping Plot")
    lines.append("")
    if png_name:
        lines.append(f"![adaptive heliox mappings]({png_name})")
    else:
        lines.append("plot not generated (matplotlib unavailable)")
    lines.append("")
    lines.append("## Group Table (Top 20)")
    lines.append("")
    lines.append("| group_key | depth_mean | num_ref | generated_count | formant_shift | hf_tilt_db_per_oct | breath_noise_level |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in rows[:20]:
        lines.append(
            "| {group_key} | {depth_mean} | {num_ref} | {generated_count} | {formant_shift_ratio:.4f} | {hf_tilt_db_per_oct:.4f} | {breath_noise_level:.6f} |".format(
                group_key=row["group_key"],
                depth_mean="-" if row["depth_mean"] is None else f"{row['depth_mean']:.3f}",
                num_ref=row["num_ref"],
                generated_count=row["generated_count"],
                formant_shift_ratio=row["formant_shift_ratio"],
                hf_tilt_db_per_oct=row["hf_tilt_db_per_oct"],
                breath_noise_level=row["breath_noise_level"],
            )
        )
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def try_plot(path: str, rows: List[Dict[str, Any]], title: str, dpi: int) -> Tuple[bool, str]:
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        return False, f"matplotlib unavailable: {e}"

    if not rows:
        return False, "no groups to plot"

    x_vals: List[float] = []
    x_labels: List[str] = []
    x_numeric = True
    for i, row in enumerate(rows):
        v = row["sort_value"]
        if v is None:
            x_numeric = False
            x_vals.append(float(i))
        else:
            x_vals.append(float(v))
        x_labels.append(row["group_key"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=dpi)
    ax1, ax2, ax3, ax4 = axes.flatten()

    y1 = [row["formant_shift_ratio"] for row in rows]
    y2 = [row["hf_tilt_db_per_oct"] for row in rows]
    y3 = [row["breath_noise_level"] for row in rows]
    y4 = [row["hf_ratio_db"] for row in rows]

    ax1.plot(x_vals, y1, marker="o", linewidth=1.8)
    ax1.set_title("Formant Shift Ratio by Group")
    ax1.set_ylabel("formant_shift_ratio")
    ax1.grid(alpha=0.35)

    ax2.plot(x_vals, y2, marker="o", linewidth=1.8)
    ax2.set_title("HF Tilt by Group")
    ax2.set_ylabel("hf_tilt_db_per_oct")
    ax2.grid(alpha=0.35)

    ax3.plot(x_vals, y3, marker="o", linewidth=1.8)
    ax3.set_title("Breath Noise Level by Group")
    ax3.set_ylabel("breath_noise_level")
    ax3.grid(alpha=0.35)

    ax4.plot(x_vals, y4, marker="o", linewidth=1.8)
    ax4.set_title("Reference HF Ratio by Group")
    ax4.set_ylabel("hf_ratio_db")
    ax4.grid(alpha=0.35)

    x_name = "depth_m (or group numeric key)" if x_numeric else "group index"
    for ax in (ax1, ax2, ax3, ax4):
        ax.set_xlabel(x_name)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(path)
    plt.close(fig)
    return True, ""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build adaptive heliox visualization report")
    p.add_argument("--profile_json", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--manifest_jsonl", type=str, default="")
    p.add_argument("--title", type=str, default="Adaptive Heliox Parameter Mappings")
    p.add_argument("--dpi", type=int, default=140)
    return p


def main() -> None:
    args = build_parser().parse_args()
    profile = read_json(args.profile_json)

    out_dir = new_output_dir(args.output_dir, [Path(args.profile_json).resolve().parent])

    group_field = str(profile.get("group_field", "depth_m"))
    generated_counts = read_manifest_group_counts(args.manifest_jsonl, group_field) if args.manifest_jsonl else {}
    rows = flatten_groups(profile, generated_counts=generated_counts)
    summary = build_summary(profile, rows)

    csv_path = out_dir / "adaptive_heliox_group_table.csv"
    json_path = out_dir / "adaptive_heliox_summary.json"
    md_path = out_dir / "adaptive_heliox_report.md"
    png_path = out_dir / "adaptive_heliox_mappings.png"

    write_group_csv(str(csv_path), rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plotted, plot_msg = try_plot(str(png_path), rows, title=args.title, dpi=args.dpi)
    write_markdown(str(md_path), summary, rows, png_path.name if plotted else "")

    print(json.dumps(
        {
            "profile_json": str(Path(args.profile_json).resolve()),
            "output_dir": str(out_dir.resolve()),
            "num_groups": len(rows),
            "csv": str(csv_path.resolve()),
            "summary_json": str(json_path.resolve()),
            "report_md": str(md_path.resolve()),
            "plot_png": str(png_path.resolve()) if plotted else "",
            "plot_warning": plot_msg,
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
