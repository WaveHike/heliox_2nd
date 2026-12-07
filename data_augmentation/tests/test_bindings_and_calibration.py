import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import yaml
import numpy as np
import soundfile as sf
from data_preparation.dataset_config import load_experiment, require_parameters

ROOT = Path(__file__).resolve().parents[1]


class BindingCalibrationTests(unittest.TestCase):
    def test_b1_external_bindings_equal_frozen_inline_digest(self):
        path=ROOT/'configs/datasets/heliox_b1.yaml'
        raw=yaml.safe_load(path.read_text())
        self.assertNotIn('condition_bindings',raw)
        bindings=load_experiment(ROOT/'configs/experiments/b1.yaml')['datasets']['heliox_b1']['condition_bindings']
        self.assertEqual(len(bindings),391)
        digest=hashlib.sha256(json.dumps(bindings,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        expected=json.loads((ROOT/'configs/bindings/heliox_b1_conditions.migration.json').read_text())
        self.assertEqual(digest,expected['canonical_mapping_sha256'])

    def test_old_inline_and_new_external_are_equivalent_and_invalid_bindings_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            ds=dict(schema_version=1,dataset_id='fixture',layout='b2_recordings',root=str(p/'data'),
                    gas_profile=None,conditions=[dict(condition_id='c',depth_m=12)])
            (p/'exp.yaml').write_text(yaml.safe_dump(dict(schema_version=1,datasets=['ds.yaml'])))
            inline=dict(ds,condition_bindings={'a.wav':'c'})
            (p/'ds.yaml').write_text(yaml.safe_dump(inline))
            a=load_experiment(p/'exp.yaml')['datasets']['fixture']['condition_bindings']
            (p/'ds.yaml').write_text(yaml.safe_dump(dict(ds,condition_bindings_file='bindings.jsonl')))
            binding=dict(dataset_id='fixture',relative_path='a.wav',condition_id='c')
            (p/'bindings.jsonl').write_text(json.dumps(binding)+'\n')
            b=load_experiment(p/'exp.yaml')['datasets']['fixture']['condition_bindings']
            self.assertEqual(a,b)
            for invalid in [dict(binding,dataset_id='other'),dict(binding,relative_path='../escape'),
                            dict(binding,condition_id='absent')]:
                (p/'bindings.jsonl').write_text(json.dumps(invalid)+'\n')
                with self.assertRaises(ValueError): load_experiment(p/'exp.yaml')
            (p/'bindings.jsonl').write_text((json.dumps(binding)+'\n')*2)
            with self.assertRaises(ValueError): load_experiment(p/'exp.yaml')

    def test_empirical_requires_evidence_and_scope_but_not_gas(self):
        gas=dict(dataset_id='fixture',condition_id='c',depth_m=88)
        require_parameters(gas,'tts_clone')
        with self.assertRaises(ValueError): require_parameters(gas,'empirical_simulation')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'training_evidence.jsonl'
            # Synthetic gate fixture; NOT a real-domain acoustic calibration.
            audio=p.parent/'audio.wav'; sf.write(audio,np.ones(100)*.1,16000)
            p.write_text(json.dumps(dict(dataset_id='fixture',split='train',approved=True,root_source_id='r',
                                        id='s',audio=str(audio)))+'\n')
            authorization=p.parent/'permission.json'
            authorization.write_text(json.dumps(dict(schema_version=1,approvals=[dict(dataset_id='fixture',
                root_source_id='r',recording_group_id='session',split='train',approved=True,
                audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),allowed_uses=['calibration'])])))
            ds=p.parent/'dataset.yaml'
            ds.write_text(yaml.safe_dump(dict(schema_version=1,dataset_id='fixture',root=str(p.parent/'raw'),
                                              layout='b2_recordings',gas_profile=None)))
            experiment=p.parent/'experiment.yaml'
            experiment.write_text(yaml.safe_dump(dict(schema_version=1,datasets=['dataset.yaml'])))
            validation=p.parent/'validation.json'
            validation.write_text(json.dumps(dict(schema_version=1,calibration_id='synthetic_fixture',
                dataset_id='fixture',review_status='approved',split='development',
                training_manifest_sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
            cal=dict(kind='empirical',verified=True,calibration_id='synthetic_fixture',dataset_id='fixture',
                     condition_ids=['c'],depth_range_m=[12,130],
                     training_manifest=str(p),training_manifest_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                     validation_evidence=str(validation),validation_evidence_sha256=hashlib.sha256(validation.read_bytes()).hexdigest(),
                     experiment=str(experiment),training_authorization=str(authorization),
                     training_authorization_sha256=hashlib.sha256(authorization.read_bytes()).hexdigest(),
                     transform_parameter_ranges={'formant_shift_ratio':[1,1.5]},
                     transform_parameters={'formant_shift_ratio':1.2})
            require_parameters(gas,'empirical_simulation',cal)
            bad=copy.deepcopy(cal)
            bad['training_authorization']=str(p.parent/'not-authorized.json')
            with self.assertRaises(ValueError): require_parameters(gas,'empirical_simulation',bad)
            bad=copy.deepcopy(cal); bad['depth_range_m']=[12,65]
            with self.assertRaises(ValueError): require_parameters(gas,'empirical_simulation',bad)
            bad=copy.deepcopy(cal); bad['transform_parameters']['formant_shift_ratio']=2
            with self.assertRaises(ValueError): require_parameters(gas,'empirical_simulation',bad)
            p.write_text(p.read_text().replace('train','test'))
            with self.assertRaises(ValueError): require_parameters(gas,'empirical_simulation',cal)


if __name__=='__main__': unittest.main()
