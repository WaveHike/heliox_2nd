"""Archive a tiny synthetic waveform/control-manifest fixture, without real data."""
import json
import os
from pathlib import Path
import sys
import math
import struct
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_preparation.dataset_config import load_experiment, file_sha256
from dataset_builder.contracts import derived_record
from dataset_builder.export_layout import infer_depth_name, link_or_copy
from provenance.runtime import asset, event


def main():
    out=Path(os.environ['PROVENANCE_OUTPUT'])
    config=Path(__file__).resolve().parents[1]/'configs/experiments/b1_b2.yaml'
    exp=load_experiment(config)
    parents=[]
    for path, sha in exp['source_fingerprints'].items():
        parents.append(asset('dataset_config','input',path,expected_sha256=sha))
    source=out/'synthetic_source.wav'
    with wave.open(str(source),'wb') as audio:
        audio.setparams((1,2,16000,4000,'NONE','not compressed'))
        audio.writeframes(b''.join(struct.pack('<h',int(3276*math.sin(2*math.pi*220*i/16000))) for i in range(4000)))
    src=asset('synthetic_fixture','intermediate',source,parents=parents,
              metadata={'not_real_heliox':True,'not_training_authorization':True})
    target=out/'synthetic_copy.wav'
    link_or_copy(source,target,'copy',False)
    with wave.open(str(target),'rb') as audio:
        frames=audio.getnframes()
        assert len(audio.readframes(frames))==frames*2
    row=derived_record(dict(dataset_id='synthetic_fixture',id='fixture1',root_source_id='fixture_event',
                            audio=str(source),text='合成波形夹具，不是语音',split='train'),
                       'fixture_copy',{'seed':1337})
    row.update(audio=str(target),audio_sha256=file_sha256(target),depth_m=12,depth_m_target=88,
               depth_name='12m',fixture_only=True,review_status='pending',duration_sec=frames/16000)
    assert infer_depth_name(row)=='88m'
    assert len(exp['datasets']['heliox_b1']['condition_bindings'])==391
    audio_id=asset('synthetic_derived_waveform','output',target,parents=[src],config=row['augmentation_parameters'])
    manifest=out/'fixture_manifest.jsonl';manifest.write_text(json.dumps(row,ensure_ascii=False)+'\n')
    asset('synthetic_manifest','output',manifest,parents=[src,audio_id])
    event('structure_smoke',seed=1337,bindings=391,fixture_frames=frames,
          model_inference=False,real_corpus_rescan=False)
    print(json.dumps({'fixture_only':True,'frames':frames,'bindings':391}))


if __name__=='__main__': main()
