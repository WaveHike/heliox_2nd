import hashlib
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from benchmark.dataset import load_audio, load_manifest
from scripts import build_manifest


def write_bundle(manifest, rows):
    """Write a named test freeze with the same two sidecars as the v1 builder."""
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    manifest.write_bytes(payload)
    checksum = hashlib.sha256(payload).hexdigest()
    manifest.with_suffix(".sha256").write_text(
        "{}  {}\n".format(checksum, manifest.name), encoding="ascii")
    stats = build_manifest.statistics(rows, checksum)
    stats["dataset_version"] = manifest.stem
    manifest.with_name(manifest.stem + "_statistics.json").write_text(
        json.dumps(stats, ensure_ascii=False), encoding="utf-8")


class DatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "fixture.jsonl"
        self.relative = "ShortSentences/12m/duan/a.wav"
        self.wav = self.root / self.relative
        self.wav.parent.mkdir(parents=True)
        with wave.open(str(self.wav), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(np.array([-32768, 0, 16384, 32767], dtype="<i2").tobytes())
        self.txt = self.wav.with_suffix(".txt")
        self.txt.write_bytes("甲，乙！\r\n".encode("utf-8-sig"))
        self.row = {
            "utterance_id": self.relative[:-4], "audio_path": self.relative,
            "reference": "甲，乙！", "depth": 12, "speaker_id": "duan", "sentence_type": "short",
            "sample_rate": 16000, "audio_duration": 4 / 16000, "over_25s": False,
            "review_status": "human_reviewed", "split": "selection",
            "audio_sha256": hashlib.sha256(self.wav.read_bytes()).hexdigest(),
            "text_sha256": hashlib.sha256(self.txt.read_bytes()).hexdigest(),
            "source_clip_path": "dataset/raw/heliox_data_processed_b1/" + self.relative,
            "source_clip_sha256": "f" * 64, "source_id": None, "session_id": None,
            "oxygen_pct": None, "helium_pct": None,
        }
        write_bundle(self.manifest, [self.row])

    def test_rows_and_pcm_scale(self):
        rows = load_manifest(self.manifest, self.root)
        self.assertEqual(rows, [self.row])
        audio = load_audio(rows[0], self.root)
        self.assertEqual(audio.dtype, np.float32)
        np.testing.assert_array_equal(audio, [-1.0, 0.0, 0.5, 32767 / 32768])

    def test_missing_and_duplicate_id(self):
        invalid = self.row.copy()
        del invalid["utterance_id"]
        for rows in ([invalid], [self.row, self.row]):
            with self.subTest(rows=len(rows)):
                write_bundle(self.manifest, rows)
                with self.assertRaisesRegex(ValueError, "utterance_id"):
                    load_manifest(self.manifest, self.root)

    def test_declared_duration_reference_and_depth_must_match_source(self):
        for field, value in [("audio_duration", 1), ("reference", "丙"), ("depth", 13)]:
            with self.subTest(field=field):
                write_bundle(self.manifest, [dict(self.row, **{field: value})])
                with self.assertRaisesRegex(ValueError, field):
                    load_manifest(self.manifest, self.root)

    def test_missing_reference_and_changed_audio(self):
        self.txt.unlink()
        with self.assertRaises((ValueError, OSError)):
            load_manifest(self.manifest, self.root)
        self.wav.write_bytes(self.wav.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "audio_sha256"):
            load_audio(self.row, self.root)

    def test_text_byte_hash_includes_newline(self):
        self.txt.write_bytes("甲，乙！\n".encode("utf-8-sig"))
        with self.assertRaisesRegex(ValueError, "text_sha256"):
            load_manifest(self.manifest, self.root)

    def test_checksum_and_statistics(self):
        self.manifest.write_bytes(self.manifest.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_manifest(self.manifest, self.root)
        write_bundle(self.manifest, [self.row])
        stats_path = self.root / "fixture_statistics.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        stats["num_utterances"] = 2
        stats_path.write_text(json.dumps(stats), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "num_utterances"):
            load_manifest(self.manifest, self.root)

    def test_official_v1_cannot_be_replaced_with_smaller_bundle(self):
        official_name = self.root / "heliox1_benchmark_v1.jsonl"
        write_bundle(official_name, [self.row])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_manifest(official_name, self.root)

    def test_relative_path_must_stay_under_root(self):
        with self.assertRaisesRegex(ValueError, "audio_path"):
            load_audio(dict(self.row, audio_path="../a.wav"), self.root)

    def test_identical_pcm_under_different_wav_headers_is_rejected(self):
        second_wav = self.wav.with_name("b.wav")
        second_wav.write_bytes(self.wav.read_bytes() + b"JUNK\x00\x00\x00\x00")
        second_wav.with_suffix(".txt").write_bytes(self.txt.read_bytes())
        second_path = second_wav.relative_to(self.root).as_posix()
        second = dict(self.row, audio_path=second_path, utterance_id=second_path[:-4],
                      audio_sha256=hashlib.sha256(second_wav.read_bytes()).hexdigest(),
                      source_clip_path="dataset/raw/heliox_data_processed_b1/" + second_path)
        write_bundle(self.manifest, [self.row, second])
        with self.assertRaisesRegex(ValueError, "duplicate.*PCM"):
            load_manifest(self.manifest, self.root)
