#!/usr/bin/env python3
"""Build the reviewed first-batch ASR manifest. Run with Python >= 3.8 on Linux."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import re
import sys
import unicodedata
import wave
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
VERSION = "heliox1_benchmark_v1"
DATA = Path("dataset/processed/heliox_data_processed_b1_16k_mono")
INVENTORY = REPO / ("dataset_analysis/heliox_data_processed_b1_normalization_"
                    "2026-10-27_183519/output_validation.csv")
TYPES = {"LongSentences": "long", "ShortSentences": "short"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference_length(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return sum(not c.isspace() and not unicodedata.category(c).startswith("P") for c in text)


def inventory():
    with INVENTORY.open(encoding="utf-8-sig", newline="") as f:
        entries = {}
        for row in csv.DictReader(f):
            path = row["relative_audio"]
            if path in entries:
                raise ValueError("duplicate path in historical inventory: " + path)
            entries[path] = row
    return entries


def read_pair(root, rel, prior):
    kind, label, speaker, filename = Path(rel).parts
    if kind not in TYPES or not re.fullmatch(r"(0|[1-9][0-9]*)m", label):
        raise ValueError("unexpected sentence type or depth directory")
    raw = (root / rel).read_bytes()
    with wave.open(io.BytesIO(raw), "rb") as wav:
        rate, frames = wav.getframerate(), wav.getnframes()
        if (rate, wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (16000, 1, 2, "NONE"):
            raise ValueError("expected 16 kHz mono PCM16, got {}".format(wav.getparams()))
        pcm = wav.readframes(frames)
        if not frames or len(pcm) != frames * 2:
            raise ValueError("empty or truncated PCM payload")
    txt_path = Path(rel).with_suffix(".txt")
    txt = (root / txt_path).read_bytes()
    reference = txt.decode("utf-8-sig").rstrip("\r\n")
    if not reference_length(reference):
        raise ValueError("empty reference after whitespace/punctuation removal")
    audio_hash, text_hash = digest(raw), digest(txt)
    for key, actual in (("relative_text", txt_path.as_posix()), ("output_audio_sha256", audio_hash),
                        ("transcript_sha256", text_hash)):
        if actual != prior[key]:
            raise ValueError("{} differs from inventory: expected {}, observed {}".format(
                key, prior[key], actual))
    return {
        "utterance_id": Path(rel).with_suffix("").as_posix(),
        "audio_path": rel, "reference": reference, "depth": int(label[:-1]),
        "speaker_id": speaker, "sentence_type": TYPES[kind],
        "sample_rate": rate, "audio_duration": frames / rate,
        "over_25s": frames > 25 * rate, "review_status": "human_reviewed",
        "audio_sha256": audio_hash, "text_sha256": text_hash,
        "source_clip_path": "dataset/raw/heliox_data_processed_b1/" + rel,
        "source_clip_sha256": prior["source_audio_sha256"],
        "source_id": None, "session_id": None, "oxygen_pct": None, "helium_pct": None,
        "split": "selection",
    }, digest(pcm)


def scan(root):
    prior = inventory()
    files = [p.relative_to(root) for p in root.rglob("*") if p.is_file()]
    wavs = {p.as_posix() for p in files if p.suffix.lower() == ".wav"}
    texts = {p.as_posix() for p in files if p.suffix.lower() == ".txt"}
    expected_texts = {Path(p).with_suffix(".txt").as_posix() for p in wavs}
    errors = []
    for message, paths in (("missing WAV from inventory", prior.keys() - wavs),
                           ("unreviewed/unlisted WAV", wavs - prior.keys()),
                           ("missing reference", expected_texts - texts),
                           ("orphan reference", texts - expected_texts)):
        errors.extend("{}: {}".format(message, path) for path in sorted(paths))
    rows = []
    seen = {field: {} for field in ("utterance_id", "audio_sha256", "pcm_sha256")}
    for rel in sorted(wavs & prior.keys()):
        try:
            row, pcm_hash = read_pair(root, rel, prior[rel])
            for field, value in (("utterance_id", row["utterance_id"]),
                                 ("audio_sha256", row["audio_sha256"]), ("pcm_sha256", pcm_hash)):
                if value in seen[field]:
                    errors.append("duplicate {}: {} and {}".format(field, seen[field][value], rel))
                seen[field][value] = rel
            rows.append(row)
        except (OSError, ValueError, wave.Error, EOFError) as exc:
            errors.append("{}: {}".format(rel, exc))
    if errors or not rows:
        raise ValueError("\n".join(errors) or "no reviewed pairs")
    return rows


def groups(rows, key):
    result = {}
    for value in sorted({r[key] for r in rows}):
        subset = [r for r in rows if r[key] == value]
        result[str(value)] = {
            "count": len(subset),
            "duration_seconds": math.fsum(r["audio_duration"] for r in subset),
            "reference_chars": sum(reference_length(r["reference"]) for r in subset),
        }
    return result


def statistics(rows, checksum):
    times = [r["audio_duration"] for r in rows]
    total = math.fsum(times)
    depths, speakers = groups(rows, "depth"), groups(rows, "speaker_id")
    long_paths = [r["audio_path"] for r in rows if r["over_25s"]]
    return {
        "dataset_version": VERSION, "manifest_sha256": checksum,
        "data_root_relative_to_repo": DATA.as_posix(),
        "sort_order": "audio_path ascending, POSIX relative path, Unicode code point order",
        "review_basis": "Project owner confirmed manual review of the first-batch audio/text pairs.",
        "inventory_relative_to_repo": INVENTORY.relative_to(REPO).as_posix(),
        "reference_char_rule": "NFKC, lowercase, exclude whitespace and Unicode punctuation; no OpenCC.",
        "num_utterances": len(rows), "total_audio_duration_seconds": total,
        "sample_rate_counts": dict(Counter(r["sample_rate"] for r in rows)),
        "num_depths": len(depths), "by_depth_m": depths,
        "num_speakers": len(speakers), "by_speaker": speakers,
        "by_sentence_type": groups(rows, "sentence_type"),
        "duration_seconds": {"min": min(times), "max": max(times), "mean": total / len(times)},
        "total_reference_chars": sum(reference_length(r["reference"]) for r in rows),
        "anomalies": {"core_integrity_errors": 0, "over_25s_count": len(long_paths),
                      "over_25s_paths": long_paths},
    }


def check_acceptance(stats):
    # Independent v1 acceptance criteria only; all statistics above come from the scan.
    expected = {"num_utterances": 391, "num_depths": 7, "over_25s_count": 2,
                "depth_counts": {"12": 56, "25": 56, "44": 55, "65": 56,
                                 "88": 56, "114": 56, "130": 56},
                "type_counts": {"long": 84, "short": 307}}
    actual = dict(stats, over_25s_count=stats["anomalies"]["over_25s_count"])
    actual["depth_counts"] = {k: v["count"] for k, v in stats["by_depth_m"].items()}
    actual["type_counts"] = {k: v["count"] for k, v in stats["by_sentence_type"].items()}
    errors = ["{}: expected {}, observed {}".format(k, v, actual[k])
              for k, v in expected.items() if actual[k] != v]
    duration = stats["total_audio_duration_seconds"]
    if round(duration, 3) != 2065.701:
        errors.append("total duration: expected 2065.701 s to nearest ms, observed {}".format(duration))
    if errors:
        raise ValueError("v1 inventory acceptance mismatch:\n" + "\n".join(errors))


def publish(directory, artifacts):
    """Serialize builders, validate existing bytes, create exclusively, checksum last."""
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(directory), os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        missing = []
        for name, data in artifacts.items():
            path = directory / name
            if path.exists():
                if path.read_bytes() != data:
                    raise ValueError("existing artifact differs: {}. Create a new version.".format(path))
            else:
                missing.append((path, data))
        if missing and (directory / (VERSION + ".sha256")).exists():
            raise ValueError("frozen bundle incomplete; inspect or restore from verified backup")
        for path, data in missing:
            with path.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        return bool(missing)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO / DATA,
                        help="location of the same reviewed first-batch data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "manifests")
    args = parser.parse_args()
    try:
        rows = scan(args.data_root)
        payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                          for r in rows).encode("utf-8")
        checksum = digest(payload)
        stats = statistics(rows, checksum)
        check_acceptance(stats)
        name = VERSION + ".jsonl"
        created = publish(args.output_dir, {
            name: payload,
            VERSION + "_statistics.json": (json.dumps(stats, ensure_ascii=False, indent=2) + "\n").encode(),
            VERSION + ".sha256": "{}  {}\n".format(checksum, name).encode("ascii"),
        })
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        parser.exit(1, "Freeze refused. Changed data requires a new reviewed version.\n{}\n".format(exc))
    print("{}: {} rows, {} s, sha256 {}".format(
        "Frozen" if created else "Verified existing freeze", len(rows),
        stats["total_audio_duration_seconds"], checksum))


if __name__ == "__main__":
    main()
