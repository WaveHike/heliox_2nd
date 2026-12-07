"""Validate an explicit training authorization sidecar against protected identities.

This validates existing permissions; it never creates/reassigns a dataset split.
"""
import argparse
import json
import re
from pathlib import Path

from .dataset_config import file_sha256, load_experiment


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_training(rows, experiment, authority, purpose, evaluation_rows=()):
    if authority.get('schema_version') != 1 or not authority.get('approvals'):
        raise ValueError('Explicit versioned training authorization required')
    groups, approvals = {}, {}
    for a in authority['approvals']:
        if not a.get('recording_group_id') or not a.get('root_source_id'):
            raise ValueError('Recording group and root identity required')
        # Group IDs are global event identities: aliases across batches need the same ID.
        for group in ['recording_group_id', 'root_source_id']:
            k = (group, a[group])
            if k in groups and groups[k] != a.get('split'):
                raise ValueError('Recording/root group crosses dataset splits')
            groups[k] = a.get('split')
        key = (a.get('dataset_id'), a['root_source_id'], a.get('audio_sha256'))
        if key in approvals:
            raise ValueError('Duplicate authorization identity')
        approvals[key] = a
    protected_hashes, protected_roots, protected_groups = set(), set(), set()
    protected_paths = set()
    for ds in experiment['datasets'].values():
        manifests = [(p, True) for p in ds.get('protected_manifests', [])]
        manifests += [(p, False) for p in ds.get('history_manifests', [])]
        for manifest, frozen in manifests:
            # Missing protection evidence is a failure, never an empty protection set.
            if not Path(manifest).is_file():
                raise ValueError(f'Protected/history usage evidence unavailable: {manifest}')
            for r in read_jsonl(manifest):
                if not frozen and r.get('split') == 'train':
                    continue
                # Original/source hashes do NOT identify a normalized current WAV.
                current_digest = r.get('audio_sha256') or r.get('sha256')
                if current_digest:
                    if not re.fullmatch(r'[0-9a-f]{64}', current_digest):
                        raise ValueError('Invalid protected current-audio SHA-256')
                    protected_hashes.add(current_digest)
                elif r.get('audio'):
                    audio = Path(r['audio'])
                    if not audio.is_absolute(): audio = Path(manifest).parent/audio
                    if not audio.is_file():
                        raise ValueError('Protected path-only identity unavailable; cannot validate copies')
                    protected_hashes.add(file_sha256(audio))
                else:
                    raise ValueError('Protected manifest row has no current-audio identity')
                for key in ['audio_sha256', 'source_clip_sha256', 'original_sha256']:
                    if r.get(key): protected_hashes.add(r[key])
                if r.get('audio'):
                    audio = Path(r['audio'])
                    if not audio.is_absolute(): audio = Path(manifest).parent/audio
                    protected_paths.add(str(audio.resolve()))
                if r.get('root_source_id'): protected_roots.add(r['root_source_id'])
                if r.get('recording_group_id'): protected_groups.add(r['recording_group_id'])
    for r in evaluation_rows:
        if r.get('root_source_id'): protected_roots.add(r['root_source_id'])
        if r.get('recording_group_id'): protected_groups.add(r['recording_group_id'])
        if r.get('audio'):
            protected_paths.add(str(Path(r['audio']).resolve()))
            protected_hashes.add(file_sha256(r['audio']))
    seen_ids = set()
    for r in rows:
        did, root = r.get('dataset_id'), r.get('root_source_id')
        if did not in experiment['datasets'] or not root or r.get('split') != 'train':
            raise ValueError('Dataset/root identity and explicit train split required')
        audio = Path(r['audio']).resolve()
        sha = file_sha256(audio)
        hashes = {sha, r.get('original_sha256'), r.get('source_audio_sha256')}
        if hashes & protected_hashes or str(audio) in protected_paths or root in protected_roots:
            raise ValueError('Training sample matches protected/frozen evaluation asset')
        if r.get('audio_sha256') and r['audio_sha256'] != sha:
            raise ValueError('Audio changed since authorization')
        a = approvals.get((did, root, sha), {})
        if a.get('recording_group_id') in protected_groups:
            raise ValueError('Recording event/device alias crosses evaluation split')
        if r.get('recording_group_id') and r['recording_group_id'] != a.get('recording_group_id'):
            raise ValueError('Recording group conflicts with authorization')
        if a.get('approved') is not True or a.get('split') != 'train' or purpose not in a.get('allowed_uses', []):
            raise ValueError('Missing approved training use for exact asset digest')
        identity = (did, r.get('id') or r.get('utt_id'))
        if not identity[1] or identity in seen_ids:
            raise ValueError('Missing/duplicate input sample identity')
        seen_ids.add(identity)
    if not rows:
        raise ValueError('No training samples')
    return {'validated_rows': len(rows), 'purpose': purpose}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--authorization', required=True)
    p.add_argument('--purpose', required=True, choices=['audio_augmentation', 'tts_prompt', 'text_augmentation', 'calibration'])
    p.add_argument('--evaluation-manifest')
    args = p.parse_args()
    print(json.dumps(validate_training(read_jsonl(args.manifest), load_experiment(args.experiment),
          json.loads(Path(args.authorization).read_text()), args.purpose,
          read_jsonl(args.evaluation_manifest) if args.evaluation_manifest else []), ensure_ascii=False))


if __name__ == '__main__': main()
