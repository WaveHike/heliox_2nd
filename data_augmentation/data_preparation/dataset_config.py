"""Dataset/condition-scoped configuration. Never infer gas from depth or another batch."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import yaml

FIELDS = ('oxygen_fraction', 'helium_fraction', 'nitrogen_fraction', 'pressure_mpa', 'temperature_c')
GAS_FREE = {'text_augmentation', 'tts_clone', 'audio_augmentation', 'depth_analysis'}


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite numeric')
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f'{name} outside range')


def validate_profile(profile, dataset_id):
    if profile.get('schema_version') != 1 or profile.get('dataset_id') != dataset_id:
        raise ValueError('Gas profile schema or dataset binding mismatch')
    if not profile.get('profile_id') or not isinstance(profile.get('source'), dict):
        raise ValueError('Profile identity/source required')
    seen = set()
    tolerance = profile.get('fraction_sum_tolerance', .001)
    _number(tolerance, 'tolerance', 0, .001)
    for r in profile['conditions']:
        cid = r.get('condition_id')
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError('Missing or duplicate condition_id')
        seen.add(cid)
        _number(r.get('depth_m'), 'depth_m', 0)
        for key in FIELDS:
            if key not in r:
                raise ValueError(f'Missing field {key}; unknown must be explicit null')
            if r[key] is not None:
                _number(r[key], key, 0 if key != 'temperature_c' else -273.15,
                        1 if key.endswith('_fraction') else None)
        fractions = [r[k] for k in FIELDS[:3]]
        known = sum(x for x in fractions if x is not None)
        if known > 1+tolerance or all(x is not None for x in fractions) and abs(known-1) > tolerance:
            raise ValueError('Gas fractions inconsistent; no renormalization allowed')
        if type(r.get('measured_verified')) is not bool or not r.get('confidence') or not r.get('parameter_source'):
            raise ValueError('Explicit source/confidence/measured_verified required')
    return profile


def _yaml(path):
    obj = yaml.safe_load(path.read_text())
    if not isinstance(obj, dict) or obj.get('schema_version') != 1:
        raise ValueError(f'Invalid configuration: {path}')
    return obj


def load_experiment(path):
    path = Path(path).resolve()
    obj = _yaml(path)
    sources = {str(path): file_sha256(path)}
    if 'experiment' in obj:
        result = load_experiment(path.parent / obj['experiment'])
        result['source_fingerprints'].update(sources)
        return result
    datasets = {}
    for name in obj.get('datasets', []):
        ds_path = (path.parent / name).resolve()
        ds = _yaml(ds_path)
        did = ds.get('dataset_id')
        if not isinstance(did, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', did) or did in datasets:
            raise ValueError('Missing or duplicate dataset_id')
        if ds.get('layout') not in {'b1_sentences', 'b2_recordings'}:
            raise ValueError('Unsupported inventory layout')
        ds['root'] = str((ds_path.parent / ds['root']).resolve())
        ds['config_path'] = str(ds_path)
        ds['profile'] = None
        ds['profile_sha256'] = None
        seen = set()
        for c in ds.get('conditions', []):
            if not c.get('condition_id') or c['condition_id'] in seen:
                raise ValueError('Duplicate dataset condition_id')
            _number(c['depth_m'], 'depth_m', 0)
            seen.add(c['condition_id'])
        if 'condition_bindings' in ds and 'condition_bindings_file' in ds:
            raise ValueError('Use inline OR external condition bindings, not both')
        bindings = ds.get('condition_bindings', {})
        if 'condition_bindings_file' in ds:
            bp = (ds_path.parent / ds['condition_bindings_file']).resolve()
            bindings = {}
            for line in bp.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row['relative_path']
                if row.get('dataset_id') != did or key in bindings:
                    raise ValueError('Binding dataset mismatch or duplicate path')
                bindings[key] = row['condition_id']
            ds['condition_bindings_file'] = str(bp)
            sources[str(bp)] = file_sha256(bp)
        declared = seen | {c['condition_id'] for c in (ds['profile'] or {}).get('conditions', [])}
        # Profile is loaded below; permit its declared IDs when no dataset conditions exist.
        if ds.get('gas_profile') is not None:
            declared |= {c['condition_id'] for c in json.loads((ds_path.parent / ds['gas_profile']).read_text())['conditions']}
        for relative, cid in bindings.items():
            rp = Path(relative)
            if rp.is_absolute() or '..' in rp.parts or str(rp) != relative or cid not in declared:
                raise ValueError('Invalid relative path or unknown condition binding')
        ds['condition_bindings'] = bindings
        for key in ['protected_manifests', 'history_manifests']:
            ds[key] = [str((ds_path.parent / p).resolve()) for p in ds.get(key, [])]
        if ds.get('gas_profile') is not None:
            gp = (ds_path.parent / ds['gas_profile']).resolve()
            ds['profile'] = validate_profile(json.loads(gp.read_text()), did)
            ds['profile_sha256'] = file_sha256(gp)
            ds['gas_profile'] = str(gp)
            sources[str(gp)] = ds['profile_sha256']
        sources[str(ds_path)] = file_sha256(ds_path)
        datasets[did] = ds
    if not datasets:
        raise ValueError('No datasets selected')
    return dict(schema_version=1, experiment=obj, datasets=datasets, source_fingerprints=sources)


def resolve_gas(dataset, condition_id, depth_m):
    did = dataset['dataset_id']
    if not condition_id:
        raise ValueError('condition_id required; depth-only lookup is forbidden')
    profile = dataset.get('profile')
    conditions = profile['conditions'] if profile is not None else dataset.get('conditions', [])
    if profile is not None:
        validate_profile(profile, did)
    matches = [r for r in conditions if r['condition_id'] == condition_id]
    if len(matches) != 1 or matches[0]['depth_m'] != depth_m:
        raise ValueError(f'Unknown/ambiguous condition or mismatched depth: {did}/{condition_id}')
    r = matches[0]
    return dict(dataset_id=did, condition_id=condition_id, depth_m=depth_m,
                profile_id=profile['profile_id'] if profile else None,
                profile_sha256=dataset.get('profile_sha256'), schema_version=1,
                **{k: r.get(k) if profile else None for k in FIELDS},
                parameter_source=r.get('parameter_source') if profile else None,
                confidence=r.get('confidence', 'unknown') if profile else 'unknown',
                measured_verified=r.get('measured_verified', False) if profile else False,
                status='recorded_unverified' if profile and not r['measured_verified'] else 'verified' if profile else 'unknown')


def require_parameters(gas, module, calibration=None):
    if module in GAS_FREE:
        return
    if module == 'empirical_simulation':
        cal = calibration or {}
        if (cal.get('kind') != 'empirical' or cal.get('verified') is not True
                or not cal.get('calibration_id') or cal.get('dataset_id') != gas.get('dataset_id')
                or gas.get('condition_id') not in cal.get('condition_ids', [])):
            raise ValueError('Verified empirical calibration and dataset/condition scope required')
        bounds = cal.get('depth_range_m', [])
        if len(bounds) != 2:
            raise ValueError('Empirical depth range required')
        for b in bounds: _number(b, 'empirical depth', 0)
        _number(gas.get('depth_m'), 'depth_m', 0)
        if not bounds[0] <= gas['depth_m'] <= bounds[1]:
            raise ValueError('Depth outside empirical calibration; no extrapolation')
        for key in ['training_manifest', 'validation_evidence']:
            evidence = cal.get(key)
            if not evidence or file_sha256(evidence) != cal.get(key + '_sha256'):
                raise ValueError(f'Missing/changed empirical evidence: {key}')
        training = [json.loads(line) for line in Path(cal['training_manifest']).read_text().splitlines() if line.strip()]
        if not training or any(r.get('dataset_id') != gas['dataset_id'] or r.get('split') != 'train'
                               or r.get('approved') is not True or not r.get('root_source_id') for r in training):
            raise ValueError('Empirical calibration evidence must use approved training assets')
        authorization = cal.get('training_authorization')
        if (not authorization or not Path(authorization).is_file()
                or file_sha256(authorization) != cal.get('training_authorization_sha256')
                or not cal.get('experiment')):
            raise ValueError('Empirical calibration requires registered training authorization')
        from .validate_dataset import validate_training
        validate_training(training, load_experiment(cal['experiment']),
                          json.loads(Path(authorization).read_text()), 'calibration')
        validation = json.loads(Path(cal['validation_evidence']).read_text())
        if (validation.get('schema_version') != 1 or validation.get('review_status') != 'approved'
                or validation.get('split') != 'development' or validation.get('dataset_id') != gas['dataset_id']
                or validation.get('calibration_id') != cal['calibration_id']
                or validation.get('training_manifest_sha256') != cal['training_manifest_sha256']):
            raise ValueError('Reviewed development validation report bound to calibration required')
        params = cal.get('transform_parameters', {})
        if not params:
            raise ValueError('Actual empirical transform parameters required')
        for key, value in params.items():
            _number(value, key)
            limits = cal.get('transform_parameter_ranges', {}).get(key, [])
            if len(limits) != 2:
                raise ValueError(f'Empirical parameter range required: {key}')
            for b in limits: _number(b, key)
            if not limits[0] <= value <= limits[1]:
                raise ValueError(f'{key} outside empirical calibration')
        return
    if module != 'physical_simulation':
        raise ValueError(f'Unknown module requirement: {module}')
    missing = [k for k in FIELDS if gas.get(k) is None]
    if missing:
        raise ValueError(f'Missing physical parameters: {missing}')
    for key in FIELDS:
        _number(gas[key], key, 0 if key != 'temperature_c' else -273.15,
                1 if key.endswith('_fraction') else None)
    if abs(sum(gas[k] for k in FIELDS[:3])-1) > .001 or gas['pressure_mpa'] <= 0:
        raise ValueError('Invalid gas sum or absolute pressure')
    if not gas.get('measured_verified') or not gas.get('profile_id') or not gas.get('profile_sha256'):
        raise ValueError('Physical simulation requires measured/verified profile')
    cal = calibration or {}
    if (cal.get('verified') is not True or any(cal.get(k) != gas[k] for k in
            ['dataset_id', 'profile_id', 'profile_sha256']) or gas['condition_id'] not in cal.get('condition_ids', [])):
        raise ValueError('Missing or mismatched verified calibration')
    bounds = cal.get('depth_range_m', [])
    if len(bounds) != 2:
        raise ValueError('Calibration depth range required')
    for bound in bounds: _number(bound, 'calibration depth', 0)
    if not bounds[0] <= gas['depth_m'] <= bounds[1]:
        raise ValueError('Depth outside calibration; no extrapolation')
    for key in FIELDS:
        limits = cal.get('parameter_ranges', {}).get(key, [])
        if len(limits) != 2:
            raise ValueError(f'Calibration range required: {key}')
        for bound in limits: _number(bound, f'calibration {key}')
        if not limits[0] <= gas[key] <= limits[1]:
            raise ValueError(f'{key} outside calibration; no extrapolation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    args = parser.parse_args()
    print(json.dumps(load_experiment(args.experiment), ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
