"""Read-only, full-decode inventory. This does not create an ASR training split."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np
import soundfile as sf

from .dataset_config import FIELDS, file_sha256, load_experiment, resolve_gas


def jsonlines(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _describe(ds, rel):
    parts = rel.parts
    if ds['layout'] == 'b1_sentences' and len(parts) == 4:
        if parts[0] not in {'ShortSentences', 'LongSentences'}:
            raise ValueError('Unknown B1 sentence directory')
        depth = re.fullmatch(r'(\d+)m', parts[1])
        speaker = parts[2].lower().removesuffix('_full')
        device = None
        role = 'speech_recording'
    elif ds['layout'] == 'b2_recordings':
        depth = re.fullmatch(r'depth_(\d+)m', parts[0])
        if parts[0] == 'background_noise':
            depth = re.search(r'_(\d+)m', rel.name)
            role = 'background_noise'
            speaker = None
            device = None
        else:
            if len(parts) != 3 or parts[1] not in {'rec_new', 'rec_old'}:
                raise ValueError('Unknown B2 recording layout')
            role = 'speech_recording'
            match = re.fullmatch(r'speaker_(jia|liu|wang|yu)', rel.stem)
            speaker = match.group(0) if match else None
            device = parts[1]
    else:
        raise ValueError('Unknown audio layout')
    if depth is None:
        raise ValueError('Unknown depth')
    return int(depth.group(1)), speaker, device, role


def _lineage(ds):
    root = Path(ds['root'])
    result = {}
    # B1 preprocessor retains the original input path and content identity.
    p = root/'normalization_report.json'
    if p.is_file():
        for r in json.loads(p.read_text()).get('files', []):
            marker = root.name+'/'
            output = r.get('output', '')
            if marker in output:
                rel = output.split(marker, 1)[1]
                result[rel] = dict(original_id=r.get('input'), original_path=r.get('input'),
                    original_sha256=r.get('input_fingerprint', {}).get('sha256'),
                    expected_current_sha256=r.get('output_fingerprint', {}).get('sha256'))
    # Latest finalized path, not old directory or recorder guesses.
    p = root/'file_changes.jsonl'
    if p.is_file():
        latest = {}
        for r in jsonlines(p):
            if r.get('action') == 'file_finalized':
                latest[r['file_id']] = r
        for fid, r in latest.items():
            marker = root.name+'/'
            final = r.get('final_path', '')
            if marker in final:
                result[final.split(marker, 1)[1]] = dict(original_id=fid,
                    original_path=r.get('original_path'), original_sha256=r.get('sha256'),
                    expected_current_sha256=r.get('sha256'))
    return result


def _wav_integrity(path):
    """Check declared RIFF chunk boundaries independently of libsndfile's frame repair."""
    size = Path(path).stat().st_size
    with Path(path).open('rb') as f:
        header = f.read(12)
        if len(header) != 12 or header[:4] not in {b'RIFF', b'RIFX'} or header[8:] != b'WAVE':
            raise ValueError('Unsupported WAV container (RIFF/RIFX required; RF64 not yet supported)')
        endian = '<' if header[:4] == b'RIFF' else '>'
        end = struct.unpack(endian+'I', header[4:8])[0]+8
        if end > size or end < 12: raise ValueError('Truncated RIFF container')
        pos = 12
        data_seen = False
        while pos < end:
            if pos+8 > end: raise ValueError('Truncated chunk header')
            f.seek(pos); tag=f.read(4); n=struct.unpack(endian+'I', f.read(4))[0]
            if pos+8+n > end: raise ValueError('Truncated declared WAV chunk')
            data_seen = data_seen or tag == b'data'
            pos += 8+n+(n%2)
        if not data_seen: raise ValueError('Missing WAV data chunk')


def _measure(path):
    _wav_integrity(path)
    h = hashlib.sha256()
    count = 0
    peak = energy = 0.
    finite = True
    with sf.SoundFile(path) as audio:
        sr, channels, expected, subtype = audio.samplerate, audio.channels, audio.frames, audio.subtype
        h.update(f'native-float64:{sr}:{channels}:'.encode())
        for block in audio.blocks(blocksize=262144, dtype='float64', always_2d=True):
            count += len(block)
            finite = finite and bool(np.isfinite(block).all())
            peak = max(peak, float(np.max(np.abs(block))))
            energy += float(np.sum(block.astype('float64')**2))
            h.update(np.asarray(block, dtype='<f8').tobytes())
    if count != expected or not count or not finite:
        raise ValueError('Truncated, empty, or non-finite decoded audio')
    return dict(sample_rate=sr, channels=channels, num_samples=count, subtype=subtype,
                duration_sec=count/sr, pcm_sha256=h.hexdigest(),
                pcm_hash_definition='native_float64_interleaved_with_sr_channels_v1',
                peak=peak, rms=(energy/(count*channels))**.5, decode_status='ok')


def inventory(experiment, output_dir):
    output_dir = Path(output_dir).resolve()
    for ds in experiment['datasets'].values():
        root = Path(ds['root']).resolve()
        if output_dir == root or root in output_dir.parents or output_dir in root.parents:
            raise ValueError('Output overlaps original dataset')
        if not root.is_dir():
            raise FileNotFoundError(root)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    rows = []
    source_files = dict(experiment['source_fingerprints'])
    historical = []
    exposures = defaultdict(list)
    observations = {}
    protected_hashes = set()
    for ds in experiment['datasets'].values():
        for role in ['protected_manifests', 'history_manifests']:
            for name in ds.get(role, []):
                path = Path(name)
                historical.append(dict(path=name, role=role, available=path.is_file()))
                if not path.is_file():
                    continue
                source_files[name] = file_sha256(path)
                for r in jsonlines(path):
                    hashes = [r.get(k) for k in ['audio_sha256', 'source_clip_sha256'] if r.get(k)]
                    for sha in hashes:
                        exposures[sha].append(dict(manifest=name, role=role, split=r.get('split', 'unknown')))
                        if role == 'protected_manifests' or r.get('split') in {'test', 'val', 'eval', 'dev', 'selection'}:
                            protected_hashes.add(sha)
    for did, ds in experiment['datasets'].items():
        root = Path(ds['root'])
        for name in ds.get('source_metadata', []):
            path = root/name
            if path.is_file(): source_files[str(path)] = file_sha256(path)
        lineage = _lineage(ds)
        depth_meta = root/'depth_metadata.jsonl'
        annotations = {r['depth_m']: dict(original_directory_name=r.get('original_directory_name'),
                        oxygen_percent_annotation=r.get('oxygen_concentration_percent'),
                        temperature_annotation=r.get('temperature'), status='unverified_capture_annotation_not_gas_profile')
                       for r in jsonlines(depth_meta)} if depth_meta.is_file() else {}
        for path in sorted(root.rglob('*.wav')):
            before = path.stat()
            rel = path.relative_to(root)
            row = dict(schema_version=2, dataset_id=did, id=f'{did}:{rel.with_suffix("").as_posix()}',
                       audio=str(path), relative_path=rel.as_posix(), split='unknown',
                       original_id=rel.as_posix(), original_path=None, original_sha256=None,
                       source_identity_status='path_only', usage_blocks=[], prompt_eligible=False,
                       physical_simulation_eligible=False, duration_sec=0., label_status='missing_aligned_sidecar')
            try:
                depth, spk, device, role = _describe(ds, rel)
                row.update(depth_m=depth, speaker_local_id=spk,
                           speaker_id=f'{did}:{spk}' if spk else None, global_person_id=None,
                           speaker_identity_status='unverified_cross_batch', recorder=device, role=role)
                candidates = [c['condition_id'] for c in ds.get('conditions', []) if c['depth_m'] == depth]
                cid = ds.get('condition_bindings', {}).get(rel.as_posix())
                row['condition_candidates'] = candidates
                row['condition_id'] = cid
                row['condition_assignment_status'] = 'explicit_asset_binding_unverified' if cid else 'unresolved'
                row['gas'] = resolve_gas(ds, cid, depth) if cid else dict(dataset_id=did,condition_id=None,
                    profile_id=None,profile_sha256=None,status='unknown',**{k:None for k in FIELDS})
                row['gas_profile_id'] = ds['profile']['profile_id'] if ds.get('profile') else None
                row['gas_profile_sha256'] = ds.get('profile_sha256')
                row['capture_annotation'] = annotations.get(depth)
                row['sha256'] = file_sha256(path)
                row.update(_measure(path))
                src = lineage.get(rel.as_posix())
                if src:
                    row.update(src)
                    row['source_identity_status'] = 'historical_mapping_hash_checked'
                    if src['expected_current_sha256'] != row['sha256']:
                        raise ValueError('Historical source identity hash mismatch')
                row['root_source_id'] = f"{did}:{row['original_id']}"
                txt = path.with_suffix('.txt')
                if txt.is_file():
                    source_files[str(txt)] = file_sha256(txt)
                    text = txt.read_text(encoding='utf-8-sig').strip()
                    row.update(text=text, text_sha256=source_files[str(txt)], txt_path=str(txt),
                               label_status='nonempty_sidecar_unverified' if text else 'empty_sidecar')
                row['historical_memberships'] = exposures[row['sha256']] + exposures.get(row.get('original_sha256'), [])
                if row['sha256'] in protected_hashes or row.get('original_sha256') in protected_hashes:
                    row['usage_blocks'].append('protected_evaluation')
                row['usage_blocks'].append('no_approved_training_split')
                if row['label_status'] != 'nonempty_sidecar_unverified': row['usage_blocks'].append('no_aligned_transcript')
                row['usage_blocks'].append('prompt_not_manually_reviewed')
                row['prompt_domain_candidate'] = ('air_candidate_depth_zero' if depth == 0 else 'heliox_candidate_depth_positive') if role=='speech_recording' else None
                row['segment_prompt_candidate'] = role == 'speech_recording' and row['duration_sec'] >= 3 and row['rms'] > 1e-6
                row['same_event_candidate'] = f'{did}:depth{depth}:{spk}' if ds['layout']=='b2_recordings' and spk and role=='speech_recording' else None
            except Exception as exc:
                row['decode_status'] = 'error'
                row['error'] = f'{type(exc).__name__}: {exc}'
                row['usage_blocks'].append('inventory_error')
            after = path.stat()
            if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
                raise RuntimeError(f'Input changed while reading: {path}')
            observations[str(path)] = [after.st_size, after.st_mtime_ns]
            rows.append(row)
            if len(rows) % 40 == 0: print(f'[inventory] {len(rows)} files decoded', flush=True)
    for name, sha in source_files.items():
        if file_sha256(name) != sha: raise RuntimeError(f'Input metadata changed: {name}')
    for name, stat in observations.items():
        now = Path(name).stat()
        if [now.st_size,now.st_mtime_ns] != stat: raise RuntimeError(f'Input changed: {name}')
    groups = defaultdict(list)
    same_event = defaultdict(list)
    for r in rows:
        for kind in ['sha256', 'pcm_sha256', 'original_sha256']:
            if r.get(kind): groups[(kind,r[kind])].append(r)
        if r.get('same_event_candidate'): same_event[r['same_event_candidate']].append(r['id'])
    cross = [dict(kind=k[0],sha256=k[1],ids=[r['id'] for r in v]) for k,v in groups.items()
             if len({r['dataset_id'] for r in v}) > 1]
    summaries = {}
    depth_rows = []
    for did in experiment['datasets']:
        rr = [r for r in rows if r['dataset_id']==did]
        def summary(v):
            return dict(audio_count=len(v),duration_sec=sum(r['duration_sec'] for r in v),
                        decode_errors=sum(r['decode_status']!='ok' for r in v),
                        labels=dict(Counter(r['label_status'] for r in v)),
                        speakers=dict(Counter(r.get('speaker_local_id') or 'unknown' for r in v if r.get('role')=='speech_recording')),
                        roles=dict(Counter(r.get('role','unknown') for r in v)),
                        formats=dict(Counter(f"{r.get('sample_rate')}Hz/{r.get('channels')}ch/{r.get('subtype')}" for r in v)),
                        prompt_candidates=dict(Counter(r.get('prompt_domain_candidate') for r in v if r.get('segment_prompt_candidate'))),
                        prompt_eligible=sum(r['prompt_eligible'] for r in v),
                        protected_evaluation=sum('protected_evaluation' in r['usage_blocks'] for r in v))
        summaries[did]=summary(rr)
        summaries[did]['depths_m']=sorted({r['depth_m'] for r in rr if r.get('depth_m') is not None})
        for depth in summaries[did]['depths_m']:
            s=summary([r for r in rr if r.get('depth_m')==depth]);depth_rows.append(dict(dataset_id=did,depth_m=depth,**s))
    report=dict(schema_version=1,datasets=summaries,source_fingerprints=source_files,
        historical_manifest_checks=historical,input_stat_checks=observations,
        leakage=dict(cross_dataset_exact_duplicates=cross,
            same_event_candidates=[dict(candidate_id=k,ids=v,status='possible_parallel_recording_not_acoustically_verified') for k,v in same_event.items() if len(v)>1],
            global_speaker_identity='unresolved_no_cross_batch_person_registry',
            near_duplicate_audio='not_performed',training_release='blocked_pending_split_identity_and_review'),
        scope='full_native_decode_file_hash_and_native_pcm_hash; no VAD/ASR/model inference')
    for name, data in [('inventory.jsonl',rows),('depth_statistics.jsonl',depth_rows),
                       ('prompt_candidates.jsonl',[r for r in rows if r.get('segment_prompt_candidate')])]:
        (output_dir/name).write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in data))
    (output_dir/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    with (output_dir/'inventory.csv').open('w',newline='') as f:
        keys=['dataset_id','id','condition_id','depth_m','speaker_local_id','role','duration_sec','sample_rate','channels','label_status','prompt_eligible','audio']
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    lines=['# 双批次资产盘点','', '完整原生音频解码；未进行ASR、VAD、身份声纹验证或训练划分。','',
           '| dataset | WAV | 秒 | 标签状态 | 可用Prompt | 评测保护 |','|---|---:|---:|---|---:|---:|']
    for did,s in summaries.items(): lines.append(f"| {did} | {s['audio_count']} | {s['duration_sec']:.3f} | {s['labels']} | {s['prompt_eligible']} | {s['protected_evaluation']} |")
    lines+=['','候选并非已获准训练资产；未知身份/划分/标签及人工审核均阻断发布。',
            f"跨批exact duplicate组：{len(cross)}。未检出不等于不存在同人、相邻切片或转码近重复。",
            '详细来源、条件、气体版本、录音组候选和逐深度统计见同目录JSONL/summary.json。']
    (output_dir/'report.md').write_text('\n'.join(lines)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',required=True)
    p.add_argument('--output-dir',required=True)
    args=p.parse_args()
    r=inventory(load_experiment(args.experiment),args.output_dir)
    print(json.dumps(r['datasets'],ensure_ascii=False,indent=2))


if __name__=='__main__': main()
