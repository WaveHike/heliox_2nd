"""Synthetic integration fixture: python -m tests.mock_experiment --work-dir DIR [--device cuda:0]."""
import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import torch
import yaml

from benchmark.adapters.base import ASRAdapter
from benchmark.runner import run_experiment
from tests.test_dataset import write_bundle


class MockAdapter(ASRAdapter):
    def load(self, cfg):
        self.device = cfg["device"]
        self.fail = cfg.get("simulate_failure", False)
        self.calls = 0
        self.weights = torch.ones(1024, device=self.device)
        return {"backend": "synthetic_torch", "precision": "fp32"}

    def transcribe(self, waveform, sample_rate):
        assert not torch.is_grad_enabled()
        assert sample_rate == 16000 and waveform.ndim == 1 and waveform.dtype == np.float32
        key = round(float(waveform[0]) * 32768)
        self.calls += 1
        if key < 10 and self.calls <= 5:
            raise RuntimeError("benchmark input before five warmups")
        if self.fail and key == 2:
            raise TimeoutError("synthetic timeout")
        torch.from_numpy(waveform).to(self.device).sum().add_(self.weights[0])
        return {1: "氣！", 2: "", 3: "潜水员"}.get(key, "预热")

    def synchronize(self):
        if self.device != "cpu":
            torch.cuda.synchronize(self.device)


def make_wav(path, key, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", ""))
        output.writeframes(np.full(frames, key, dtype="<i2").tobytes())


def fixture(base, device, fail=False):
    root = base / "data"
    rows = []
    for key, depth, ref in [(1, 12, "气"), (2, 12, "下潜"), (3, 88, "潜水")]:
        relative = "ShortSentences/{}m/mock/{}.wav".format(depth, key)
        wav = root / relative
        make_wav(wav, key, 1600 * key)
        wav.with_suffix(".txt").write_text(ref, encoding="utf8")
        rows.append(dict(utterance_id=relative[:-4], audio_path=relative, reference=ref,
                         depth=depth, speaker_id="mock", sentence_type="short", sample_rate=16000,
                         review_status="human_reviewed", split="selection", over_25s=False,
                         audio_sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                         text_sha256=hashlib.sha256(ref.encode()).hexdigest(), audio_duration=key / 10,
                         source_id=None, session_id=None, oxygen_pct=None, helium_pct=None))
    manifest = base / "synthetic.jsonl"
    write_bundle(manifest, rows)
    warmup = [base / "dev" / "{}.wav".format(i) for i in range(5)]
    for i, path in enumerate(warmup):
        make_wav(path, 10 + i, (i + 1) * 2500)
    registry = base / "registry.yaml"
    cfg = dict(enabled=True, device=device, model_name="Synthetic waveform mock", checkpoint_id="synthetic",
               revision="1", adapter="tests.mock_experiment:MockAdapter", simulate_failure=fail)
    registry.write_text(yaml.safe_dump({"models": {"mock": cfg}}))
    return registry, warmup, manifest, root


def run_fixture(base, device, fail=False, output_root=None, config_version=None, resume=False):
    registry, dev, manifest, root = fixture(base, device, fail)
    return run_experiment("mock", registry, dev, output_root or base / "results",
                          manifest=manifest, data_root=root, synthetic=True, config_version=config_version, resume=resume)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    p.add_argument("--output-root", type=Path)
    p.add_argument("--config-version", default="v1")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    out = run_fixture(args.work_dir, args.device, output_root=args.output_root,
                      config_version=args.config_version, resume=args.resume)
    print(out.resolve())
    summary = json.loads((out / "summary.json").read_text())
    print(json.dumps({"status": summary["status"], "metrics": summary["metrics"]}))
    if summary["status"] != ("complete" if args.device == "cuda:0" else "memory_unavailable"):
        raise SystemExit(1)
