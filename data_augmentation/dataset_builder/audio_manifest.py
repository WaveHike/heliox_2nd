"""General augmentation control branch. Requires approved training assets.

This branch does not simulate heliox and never changes labels or dataset splits.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_augmentation.transforms import (load_audio_mono, normalize_peak, speed_perturb,
                                         add_white_noise_snr, add_simple_reverb)
from data_preparation.dataset_config import load_experiment, file_sha256
from data_preparation.validate_dataset import read_jsonl, validate_training
from dataset_builder.contracts import derived_record, new_output_dir


def update_sample_identity(row, aug_tag, parameters=None):
    row = dict(row)
    if row.get('audio') and Path(row['audio']).is_file():
        row['audio_sha256'] = file_sha256(row['audio'])
    return derived_record(row, aug_tag, parameters)


def write_jsonl(path, rows):
    with Path(path).open('x') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', required=True)
    p.add_argument('--authorization', required=True)
    p.add_argument('--input_train_jsonl', required=True)
    p.add_argument('--input_eval_jsonl', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--variants', default='speed09,speed11,noise,reverb')
    p.add_argument('--seed', type=int, default=1337)
    p.add_argument('--max_samples', type=int, default=0)
    p.add_argument('--no_keep_original', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p


def main():
    args = build_parser().parse_args()
    exp = load_experiment(args.experiment)
    authority = json.loads(Path(args.authorization).read_text())
    rows = read_jsonl(args.input_train_jsonl)
    evaluation = read_jsonl(args.input_eval_jsonl)
    validate_training(rows, exp, authority, 'audio_augmentation', evaluation)
    if args.max_samples < 0:
        raise ValueError('max_samples must be nonnegative')
    if args.max_samples:
        rows = rows[:args.max_samples]
    variants = args.variants.split(',')
    allowed = {'speed09', 'speed11', 'noise', 'reverb'}
    if not variants or len(set(variants)) != len(variants) or any(v not in allowed for v in variants):
        raise ValueError('Only distinct general control variants allowed; heliox requires a separate calibrated branch')
    plan = dict(samples=len(rows), tasks=len(rows)*len(variants), variants=variants, seed=args.seed)
    if args.dry_run:
        print(json.dumps(plan)); return
    roots = [ds['root'] for ds in exp['datasets'].values()]
    roots += [Path(args.input_train_jsonl).resolve().parent, Path(args.input_eval_jsonl).resolve().parent]
    out = new_output_dir(args.output_dir, roots)
    wav_dir = out/'audio'; wav_dir.mkdir()
    random.seed(args.seed); np.random.seed(args.seed)
    results, original_sec, augmented_sec = [], 0., 0.
    for row in rows:
        wav, sr = load_audio_mono(row['audio'])
        if not wav.size or not np.all(np.isfinite(wav)) or np.max(np.abs(wav)) == 0:
            raise ValueError(f'Invalid/empty/silent audio: {row["audio"]}')
        if not args.no_keep_original:
            results.append(dict(row)); original_sec += len(wav)/sr
        for tag in variants:
            params = dict(seed=args.seed, peak=.98)
            if tag in {'speed09', 'speed11'}:
                factor = .9 if tag == 'speed09' else 1.1
                params.update(factor=factor)
                aug = speed_perturb(wav, factor)
            elif tag == 'noise':
                snr = random.uniform(14.,24.); params.update(snr_db=snr)
                aug = add_white_noise_snr(wav, snr)
            else:
                rt60=random.uniform(.08,.22); mix=random.uniform(.12,.26)
                params.update(rt60_sec=rt60, mix=mix)
                aug = add_simple_reverb(wav, sr, rt60, mix)
            rec = update_sample_identity(row, tag, params)
            target = wav_dir/(rec['id']+'.wav')
            if target.exists():
                raise FileExistsError('Derived sample identity collision')
            sf.write(target, normalize_peak(aug), sr, subtype='PCM_16')
            decoded, decoded_sr = sf.read(target, dtype='float64')
            if decoded_sr != sr or len(decoded) != len(aug) or not np.all(np.isfinite(decoded)):
                raise ValueError(f'Generated audio failed validation: {target}')
            rec.update(audio=str(target), audio_sha256=file_sha256(target), sample_rate=sr,
                       duration_sec=len(aug)/sr, quality_status='waveform_checked', review_status='pending')
            results.append(rec); augmented_sec += len(aug)/sr
    write_jsonl(out/'train.jsonl', results)
    write_jsonl(out/'evaluation.jsonl', evaluation)
    report = dict(plan, output_rows=len(results), original_kept_seconds=original_sec,
                  augmented_seconds=augmented_sec, output_seconds=original_sec+augmented_sec,
                  source_fingerprints=exp['source_fingerprints'],
                  authorization_sha256=file_sha256(args.authorization))
    (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__': main()
