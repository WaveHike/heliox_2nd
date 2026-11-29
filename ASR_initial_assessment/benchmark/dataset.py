"""Read and verify a frozen Heliox selection manifest before model inference."""
import io
import json
import re
import wave
from pathlib import Path

import numpy as np

from scripts import build_manifest as freeze


V1_SHA256 = "2ac57842a6be5f82d0d7935d7c4d7dba6bdb41c6327bd7b87575425c34ef7e9a"


def _input_path(root, relative, field):
    if not isinstance(relative, str) or not relative:
        raise ValueError("invalid {}: {!r}".format(field, relative))
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != relative:
        raise ValueError("{} must be a canonical relative path: {}".format(field, relative))
    resolved = (root / path).resolve()
    if root not in resolved.parents:
        raise ValueError("{} outside data root: {}".format(field, relative))
    return resolved


def _verified_pcm(row, root):
    path = _input_path(root, row["audio_path"], "audio_path")
    raw = path.read_bytes()
    if freeze.digest(raw) != row["audio_sha256"]:
        raise ValueError("audio_sha256 mismatch: {}".format(path))
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav:
            frames, rate = wav.getnframes(), wav.getframerate()
            if (wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (1, 2, "NONE"):
                raise ValueError("expected mono PCM16 WAV: {}".format(path))
            if rate != 16000 or rate != row["sample_rate"]:
                raise ValueError("sample_rate mismatch or unsupported WAV: {}".format(path))
            pcm = wav.readframes(frames)
    except (wave.Error, EOFError) as exc:
        raise ValueError("invalid WAV {}: {}".format(path, exc)) from exc
    if not frames or len(pcm) != frames * 2:
        raise ValueError("empty or truncated PCM: {}".format(path))
    if frames / rate != row["audio_duration"]:
        raise ValueError("audio_duration mismatch: {}".format(path))
    if row["over_25s"] is not (frames > 25 * rate):
        raise ValueError("over_25s mismatch: {}".format(path))
    return pcm


def load_audio(row, data_root):
    """Return contiguous mono float32 samples on the PCM16 scale [-1, 1)."""
    pcm = _verified_pcm(row, Path(data_root).resolve())
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768)


def _verify_row(row, root):
    rel = Path(row["audio_path"])
    if len(rel.parts) != 4 or rel.suffix != ".wav":
        raise ValueError("invalid audio_path: {}".format(rel))
    kind, label, speaker, _ = rel.parts
    if kind not in freeze.TYPES or not re.fullmatch(r"(0|[1-9][0-9]*)m", label):
        raise ValueError("invalid sentence type or depth in audio_path: {}".format(rel))
    expected = {"utterance_id": rel.with_suffix("").as_posix(),
                "depth": int(label[:-1]), "speaker_id": speaker, "sentence_type": freeze.TYPES[kind],
                "sample_rate": 16000, "review_status": "human_reviewed", "split": "selection"}
    for field, value in expected.items():
        if type(row[field]) is not type(value) or row[field] != value:
            raise ValueError("{} mismatch for {}".format(field, rel))
    text = _input_path(root, rel.with_suffix(".txt").as_posix(), "text_path").read_bytes()
    if freeze.digest(text) != row["text_sha256"]:
        raise ValueError("text_sha256 mismatch: {}".format(rel))
    reference = text.decode("utf-8-sig").rstrip("\r\n")
    if row["reference"] != reference or not freeze.reference_length(reference):
        raise ValueError("empty or inconsistent reference: {}".format(rel))
    return freeze.digest(_verified_pcm(row, root))


def load_manifest(path, data_root):
    """Verify sidecars and every WAV/TXT pair. Return JSON rows in frozen order.

    Supply the processed audio directory as data_root. Sidecars must be siblings
    of <version>.jsonl named <version>.sha256 and <version>_statistics.json.
    """
    path, root = Path(path), Path(data_root).resolve()
    payload = path.read_bytes()
    checksum = freeze.digest(payload)
    sidecar = path.with_suffix(".sha256").read_text(encoding="ascii").split()
    if sidecar != [checksum, path.name]:
        raise ValueError("manifest SHA-256 sidecar mismatch: {}".format(path))
    if path.stem == freeze.VERSION and checksum != V1_SHA256:
        raise ValueError("frozen v1 SHA-256 mismatch: {}".format(path))

    rows = []
    ids, pcm_hashes = set(), set()
    for number, line in enumerate(payload.splitlines(), 1):
        try:
            row = json.loads(line.decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError("expected JSON object")
            utterance_id = row["utterance_id"]
            if not isinstance(utterance_id, str) or not utterance_id:
                raise ValueError("invalid utterance_id")
            if utterance_id in ids:
                raise ValueError("duplicate utterance_id: {}".format(utterance_id))
            pcm_hash = _verify_row(row, root)
            if pcm_hash in pcm_hashes:
                raise ValueError("duplicate PCM: {}".format(utterance_id))
            if rows and row["audio_path"] <= rows[-1]["audio_path"]:
                raise ValueError("audio_path out of order: {}".format(utterance_id))
        except (KeyError, TypeError, OSError, ValueError) as exc:
            raise ValueError("{} line {}: {}".format(path, number, exc)) from exc
        ids.add(utterance_id)
        pcm_hashes.add(pcm_hash)
        rows.append(row)
    if not rows:
        raise ValueError("empty manifest: {}".format(path))

    stats_path = path.with_name(path.stem + "_statistics.json")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    expected = freeze.statistics(rows, checksum)
    # JSON object keys are strings, including sample rates keyed by integer in Python.
    expected["sample_rate_counts"] = {str(k): v for k, v in expected["sample_rate_counts"].items()}
    expected["dataset_version"] = path.stem
    for field, value in expected.items():
        if not isinstance(stats, dict) or stats.get(field) != value:
            raise ValueError("statistics mismatch for {}: {}".format(field, stats_path))
    return rows


def load_pilot_manifest(path, root, frozen):
    """Engineering fixtures only. The numeric groups stand for duration bands, never depth in m."""
    path, root = Path(path), Path(root)
    payload = path.read_bytes()
    if path == frozen or path.with_suffix(".sha256").read_text().split() != [freeze.digest(payload), path.name]:
        raise ValueError("invalid pilot manifest/checksum")
    official_audio = {json.loads(line)["audio_sha256"] for line in frozen.read_bytes().splitlines()}
    rows = [json.loads(line) for line in payload.splitlines()]
    if not 10 <= len(rows) <= 20 or len({r["utterance_id"] for r in rows}) != len(rows):
        raise ValueError("pilot requires 10–20 unique utterances")
    for row in rows:
        if row["audio_sha256"] in official_audio or not row["reference"].strip():
            raise ValueError("benchmark overlap or empty pilot reference")
        _verified_pcm(row, root.resolve())
        seconds = row["audio_duration"]
        group = 1 if seconds < 5 else 2 if seconds <= 25 else 3
        if group != row["validation_group"]:
            raise ValueError("duration band mismatch")
        row["depth"] = group  # compatibility with the seven-metric aggregator
    if {r["depth"] for r in rows} != {1, 2, 3}:
        raise ValueError("pilot must cover short, medium and >25 s inputs")
    return rows
