"""Read-only replay of Zipformer raw records and NVML samples."""
import argparse
import hashlib
import json
import wave

import numpy as np

from benchmark.dataset import load_manifest, load_pilot_manifest
from benchmark.runner import PROJECT, FROZEN, DATA
from scripts.summarize_results import verify_experiment


def pcm_hash(path):
    with wave.open(str(path)) as stream:
        return hashlib.sha256(stream.readframes(stream.getnframes())).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['pilot', 'benchmark'], default='pilot')
    args = parser.parse_args()
    pilot = args.stage == 'pilot'
    dev = PROJECT / 'development/sensevoice/sensevoice_dev.jsonl'
    manifest = dev if pilot else FROZEN
    rows = load_pilot_manifest(dev, dev.parent, FROZEN) if pilot else load_manifest(FROZEN, DATA)
    directory = PROJECT / 'results/zipformer_transducer' / args.stage
    if not pilot:
        directory /= FROZEN.stem
    directory /= 'fp32_v1'
    summary, observations, env = verify_experiment(directory, 'zipformer_transducer', manifest, rows,
                                                   'pilot_v1' if pilot else 'offline_v1')
    assert all(len(run) == len(rows) and all(r['status'] == 'ok' for r in run) for run in observations)
    assert summary['repeat_statistics']['prediction_mismatch_count'] == 0
    memory_stats = []
    for number in range(1, 4):
        folder = directory / ('run_%02d' % number)
        state = json.loads((folder / 'worker_state.json').read_text())
        assert state['runtime']['parameter_dtype'] == 'float32' and state['runtime']['provider'] == 'cuda'
        evidence = state['runtime']['cuda_node_assignment_evidence']
        assert all(evidence[key] > 0 for key in ('encoder_cuda_nodes', 'decoder_cuda_nodes', 'joiner_cuda_nodes'))
        memory = [json.loads(line) for line in (folder / 'gpu_memory.jsonl').read_text().splitlines()]
        assert all(m['valid'] and not m['other_compute_pids'] for m in memory)
        gaps = np.diff([m['monotonic_ns'] for m in memory]) / 1e6
        memory_stats.append(dict(run=number, samples=len(memory), mean_ms=float(gaps.mean()),
                                 p95_ms=float(np.percentile(gaps, 95)), max_ms=float(gaps.max())))
    groups = [
        {pcm_hash(dev.parent / r['audio_path']) for r in load_pilot_manifest(dev, dev.parent, FROZEN)},
        {pcm_hash(p) for p in (dev.parent / 'warmup').glob('*.wav')},
        {pcm_hash(DATA / r['audio_path']) for r in load_manifest(FROZEN, DATA)},
    ]
    overlaps = [len(groups[a] & groups[b]) for a, b in [(0, 1), (0, 2), (1, 2)]]
    assert overlaps == [0, 0, 0]
    report = dict(status='verified', stage=args.stage, experiment_id=summary['experiment_id'],
                  counts=[len(run) for run in observations], prediction_mismatches=0,
                  metrics=summary['metrics'], nvml=memory_stats, pcm_overlap_counts=overlaps,
                  directory=str(directory), software=env)
    target = PROJECT / 'development/zipformer_evidence' / (args.stage + '_verification.json')
    target.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
