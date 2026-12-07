"""Sample lineage and exclusive output ownership shared by small utilities."""
import hashlib
import json
import re
from pathlib import Path


def new_output_dir(path, protected_roots=()):
    path = Path(path).absolute()
    resolved = path.resolve()
    for root in protected_roots:
        root = Path(root).resolve()
        if resolved == root or root in resolved.parents or resolved in root.parents:
            raise ValueError('Output overlaps protected input root')
    # mkdir(exist_ok=False) also rejects symlinks and empty historical runs.
    path.mkdir(parents=True, exist_ok=False)
    return path


def derived_record(row, method, parameters=None, text=None):
    """Stable identity from parent identity, batch, input and actual transform config."""
    parent = row.get('id') or row.get('utt_id') or row.get('uid')
    if not parent or not row.get('dataset_id'):
        raise ValueError('Parent sample identity and dataset_id required')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', row['dataset_id']):
        raise ValueError('dataset_id must be a safe file namespace')
    if row.get('split') not in (None, 'train'):
        raise ValueError('Cannot augment non-training sample')
    identity = dict(dataset_id=row['dataset_id'], parent_id=parent,
                    root_source_id=row.get('root_source_id', parent),
                    input_audio=row.get('audio') or row.get('source_audio'),
                    input_sha256=row.get('audio_sha256'), method=method,
                    parameters=parameters or {}, text=text if text is not None else row.get('text'))
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                      allow_nan=False).encode()).hexdigest()[:24]
    result = dict(row)
    result.update(id=f"{row['dataset_id']}__{digest}", utt_id=f"{row['dataset_id']}__{digest}",
                  uid=f"{row['dataset_id']}__{digest}", parent_id=parent, source_id=parent,
                  root_source_id=identity['root_source_id'], augmented=True, aug_type=method,
                  source_audio=row.get('audio') or row.get('source_audio'),
                  augmentation_parameters=parameters or {})
    # Source digests must not masquerade as generated-file digests.
    if 'audio_sha256' in result:
        result['source_audio_sha256'] = result.pop('audio_sha256')
    return result


def is_augmented(row, merge_source_key='merge_source', aug_tag='aug'):
    if 'augmented' in row and type(row['augmented']) is not bool:
        raise ValueError('augmented must be boolean')
    evidence = bool(row.get('aug_type')) or row.get(merge_source_key) == aug_tag
    if row.get('augmented') is False and evidence:
        raise ValueError('Conflicting augmentation markers')
    return row.get('augmented') is True or evidence
