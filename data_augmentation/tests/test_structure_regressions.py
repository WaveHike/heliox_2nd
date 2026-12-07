"""Small synthetic fixtures; no model inference or real corpus rescan."""
import copy
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def relocated(new, old):
    try:
        return importlib.import_module(new)
    except ModuleNotFoundError as e:
        if not new.startswith(e.name):
            raise
        return importlib.import_module(old)


class StructureRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p = Path(self.tmp.name)

    def pipeline(self):
        return importlib.import_module('audio_augmentation.text_aug_cosyvoice_helium_pipeline')

    def builder(self):
        m = self.pipeline()
        b = object.__new__(m.CorpusBuilder)
        b.root = self.p
        b.out_cfg = types.SimpleNamespace(save_intermediate_texts=False)
        b.augmentor = types.SimpleNamespace(augment_one=lambda text: [
            dict(source_text=text, aug_text='检查氧气压力', method='template')])
        return b

    def test_metadata_cannot_overwrite_augmented_text(self):
        row = self.builder().augment_texts(['检查设备'], [dict(
            dataset_id='b2', id='source', audio='/original.wav', text='检查设备',
            uid='inherited', root_source_id='event/segment', condition_id='c')])[0]
        self.assertEqual(row['text'], '检查氧气压力')
        self.assertEqual(row['source_text'], '检查设备')
        self.assertNotEqual(row['id'], 'source')
        self.assertNotEqual(row['uid'], 'inherited')
        self.assertNotIn('audio', row)
        self.assertEqual(row['source_audio'], '/original.wav')
        self.assertEqual(row['review_status'], 'pending')

    def test_generated_audio_and_identity_point_to_new_sample(self):
        b = self.builder()
        b.ordinary_root = self.p/'air'; b.ordinary_root.mkdir()
        b.helium_root = self.p/'helium'; b.helium_root.mkdir()
        # Explicit synthesizer double: checks manifest plumbing, NOT TTS quality.
        b.tts = types.SimpleNamespace(synthesize=lambda text, path: sf.write(path, np.ones(1600)*.1, 16000))
        b.helium = types.SimpleNamespace(cfg=types.SimpleNamespace(sample_rate=16000),
            transform=lambda wav, sr, **kw: (wav, {'fixture':True}))
        row = dict(dataset_id='b2', id='old', uid='text_variant', audio='/original.wav',
                   root_source_id='recording', text='检查设备', source_text='检查设备')
        out = b.synthesize_and_transform_one(row)
        self.assertEqual(out['audio'], out['helium_wav'])
        self.assertTrue(Path(out['audio']).is_file())
        self.assertNotEqual(out['id'], row['id'])
        self.assertTrue(out['augmented'])
        self.assertEqual(out['root_source_id'], 'recording')

    def test_sample_identity_avoids_cross_batch_and_source_collisions(self):
        m = relocated('dataset_builder.audio_manifest', 'data_preparation.build_heliox_audio_augmented_manifest')
        row = dict(id='same', dataset_id='b1', audio='/a.wav', split='train')
        a = m.update_sample_identity(row, 'noise')
        b = m.update_sample_identity(dict(row, dataset_id='b2'), 'noise')
        c = m.update_sample_identity(dict(row, audio='/b.wav'), 'noise')
        self.assertEqual(len({a['id'], b['id'], c['id']}), 3)
        self.assertEqual(a, m.update_sample_identity(row, 'noise'))
        with self.assertRaises(ValueError):
            m.update_sample_identity(dict(row, split='test'), 'noise')

    def test_export_uses_target_depth_and_rejects_traversal(self):
        m = relocated('dataset_builder.export_layout', 'data_preparation.export_manifest_to_heliox_layout')
        self.assertEqual(m.infer_depth_name(dict(depth_name='12m', depth_m=12, depth_m_target=88)), '88m')
        self.assertEqual(m.infer_depth_name(dict(depth_name='12m', depth_m=12)), '12m')
        with self.assertRaises(ValueError):
            m.infer_depth_name(dict(depth_name='../../escape'))

    def test_qc_recognizes_new_and_legacy_augmented_flags(self):
        m = relocated('quality_control.filter_manifest', 'data_preparation.filter_augmented_train_manifest')
        original = self.p/'orig.wav'; augmented = self.p/'aug.wav'
        sf.write(original, np.ones(16000)*.1, 16000)
        sf.write(augmented, np.ones(16000)*.2, 16000)
        for marker in [dict(augmented=True, aug_type='speed'), dict(merge_source='aug')]:
            rows = [dict(id='orig', audio=str(original), text='检查设备'),
                    dict(id='new-unrelated-id', source_id='orig', audio=str(augmented), text='检查设备', **marker)]
            inp=self.p/'in.jsonl'; inp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            out=self.p/('out'+str(len(marker))+'.jsonl'); summary=out.with_suffix('.json')
            argv=['qc','--input_merged_jsonl',str(inp),'--output_train_jsonl',str(out),
                  '--output_summary_json',str(summary)]
            with patch.object(sys,'argv',argv): m.main()
            report=json.loads(summary.read_text())
            self.assertEqual(report['counts']['orig_rows_in'],1)
            self.assertEqual(report['counts']['aug_rows_in'],1)
            self.assertEqual(report['counts']['aug_rows_kept'],1)
            self.assertEqual(len(out.read_text().splitlines()),2)

    def test_legacy_generation_cli_fails_before_output(self):
        for name in ['text_aug_cosyvoice_helium_pipeline','parametric_deepsea_degradation_pipeline']:
            r=subprocess.run([sys.executable,'-m',f'audio_augmentation.{name}'], cwd=ROOT,
                             capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0)
            self.assertIn('legacy',r.stderr.lower())

    def test_output_directory_cannot_overwrite_history(self):
        try: m=importlib.import_module('dataset_builder.contracts')
        except ModuleNotFoundError: m=None
        self.assertIsNotNone(m,'Output ownership guard missing')
        history=self.p/'history'; history.mkdir(); (history/'important').write_text('keep')
        with self.assertRaises(FileExistsError): m.new_output_dir(history)
        with self.assertRaises(ValueError): m.new_output_dir(self.p/'raw'/'out',[self.p/'raw'])
        self.assertEqual((history/'important').read_text(),'keep')

    def test_training_authority_rejects_frozen_bytes_and_group_leak(self):
        try: m=importlib.import_module('data_preparation.validate_dataset')
        except ModuleNotFoundError: m=None
        self.assertIsNotNone(m,'Training permission validation missing')
        from data_preparation.dataset_config import file_sha256
        audio=self.p/'a.wav'; sf.write(audio,np.ones(100)*.1,16000)
        protected=self.p/'frozen.jsonl'; sha=file_sha256(audio)
        protected.write_text(json.dumps(dict(audio_sha256=sha,split='selection'))+'\n')
        row=dict(dataset_id='fixture',id='a',root_source_id='event',audio=str(audio),split='train')
        approval=dict(dataset_id='fixture',root_source_id='event',audio_sha256=sha,
                      recording_group_id='session',split='train',approved=True,allowed_uses=['audio_augmentation'])
        authority=dict(schema_version=1,approvals=[approval])
        exp=dict(datasets={'fixture':dict(protected_manifests=[str(protected)])})
        with self.assertRaisesRegex(ValueError,'protected|frozen'):
            m.validate_training([row],exp,authority,'audio_augmentation')
        exp['datasets']['fixture']['protected_manifests']=[]
        m.validate_training([row],exp,authority,'audio_augmentation')
        bad=copy.deepcopy(authority); bad['approvals'].append(dict(approval,split='test',audio_sha256='b'*64))
        with self.assertRaises(ValueError): m.validate_training([row],exp,bad,'audio_augmentation')
        bad=copy.deepcopy(authority); bad['approvals'][0]['approved']=False
        with self.assertRaises(ValueError): m.validate_training([row],exp,bad,'audio_augmentation')

    def test_training_rejects_eval_device_alias_and_historical_eval_digest(self):
        from data_preparation.validate_dataset import validate_training
        from data_preparation.dataset_config import file_sha256
        audio=self.p/'a.wav'; sf.write(audio,np.ones(100)*.1,16000)
        row=dict(dataset_id='fixture',id='a',root_source_id='rec1',audio=str(audio),split='train')
        approval=dict(dataset_id='fixture',root_source_id='rec1',audio_sha256=file_sha256(audio),
                      recording_group_id='same_event',split='train',approved=True,allowed_uses=['audio_augmentation'])
        exp=dict(datasets={'fixture':dict(protected_manifests=[])})
        with self.assertRaises(ValueError):
            validate_training([row],exp,dict(schema_version=1,approvals=[approval]),'audio_augmentation',
                              [dict(root_source_id='different_device_rec',recording_group_id='same_event')])
        history=self.p/'historical_eval.jsonl'; history.write_text(json.dumps(dict(split='test',audio_sha256=file_sha256(audio)))+'\n')
        exp['datasets']['fixture']['history_manifests']=[str(history)]
        with self.assertRaises(ValueError):
            validate_training([row],exp,dict(schema_version=1,approvals=[approval]),'audio_augmentation')

    def test_qc_rejects_truncated_container(self):
        from quality_control.filter_manifest import get_duration_sec
        path=self.p/'truncated.wav'; sf.write(path,np.ones(16000)*.1,16000)
        path.write_bytes(path.read_bytes()[:-100])
        with self.assertRaises(ValueError): get_duration_sec(path)

    def test_frozen_path_only_manifest_blocks_byte_identical_copy(self):
        from data_preparation.validate_dataset import validate_training
        from data_preparation.dataset_config import file_sha256
        original=self.p/'original.wav'; sf.write(original,np.ones(200)*.1,16000)
        copied=self.p/'copied.wav'; copied.write_bytes(original.read_bytes())
        manifest=self.p/'frozen.jsonl'
        row=dict(dataset_id='f',id='c',root_source_id='c',split='train',audio=str(copied))
        auth=dict(schema_version=1,approvals=[dict(dataset_id='f',root_source_id='c',recording_group_id='event',
            audio_sha256=file_sha256(copied),split='train',approved=True,allowed_uses=['audio_augmentation'])])
        for source_digest in [{},{'original_sha256':'0'*64},{'source_clip_sha256':'0'*64}]:
            manifest.write_text(json.dumps(dict(audio=str(original),**source_digest))+'\n')
            with self.assertRaises(ValueError):
                validate_training([row],dict(datasets={'f':dict(protected_manifests=[str(manifest)])}),auth,'audio_augmentation')

    def test_qc_separates_same_source_id_across_batches(self):
        from quality_control.filter_manifest import main
        rows=[]
        for batch,seconds in [('b1',1),('b2',2)]:
            audio=self.p/(batch+'.wav');sf.write(audio,np.ones(seconds*16000)*.1,16000)
            rows.append(dict(dataset_id=batch,id='same',text='检查设备',audio=str(audio)))
        aug=self.p/'aug.wav';sf.write(aug,np.ones(32000)*.2,16000)
        rows.append(dict(dataset_id='b2',id='derived',source_id='same',text='检查设备',audio=str(aug),augmented=True))
        inp=self.p/'in.jsonl';inp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        summary=self.p/'summary.json'
        with patch.object(sys,'argv',['qc','--input_merged_jsonl',str(inp),'--output_train_jsonl',str(self.p/'out.jsonl'),
                                     '--output_summary_json',str(summary)]):main()
        self.assertEqual(json.loads(summary.read_text())['counts']['aug_rows_kept'],1)

    def test_identity_includes_current_input_content(self):
        from dataset_builder.audio_manifest import update_sample_identity
        audio=self.p/'source.wav';sf.write(audio,np.ones(100)*.1,16000)
        row=dict(dataset_id='f',id='same',audio=str(audio),split='train')
        a=update_sample_identity(row,'speed09')
        sf.write(audio,np.ones(100)*.2,16000)
        b=update_sample_identity(row,'speed09')
        self.assertNotEqual(a['id'],b['id'])

    def test_dataset_id_cannot_escape_output_namespace(self):
        from dataset_builder.contracts import derived_record
        from data_preparation.dataset_config import load_experiment
        import yaml
        row=dict(dataset_id='/raw/escape',id='parent',audio='/input.wav')
        with self.assertRaises(ValueError): derived_record(row,'noise')
        (self.p/'ds.yaml').write_text(yaml.safe_dump(dict(schema_version=1,dataset_id='../raw',
            root=str(self.p/'raw'),layout='b2_recordings',gas_profile=None)))
        (self.p/'exp.yaml').write_text(yaml.safe_dump(dict(schema_version=1,datasets=['ds.yaml'])))
        with self.assertRaises(ValueError): load_experiment(self.p/'exp.yaml')

    def test_legacy_text_cli_cannot_bypass_training_and_review_gate(self):
        text=self.p/'source.txt';text.write_text('检查氧气设备\n')
        out=self.p/'text_output'
        r=subprocess.run([sys.executable,'-m','text_augmentation.text_augmentation_project',
                          '--input_texts',str(text),'--output_dir',str(out),'--methods','synonym'],
                         cwd=ROOT,capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0)
        self.assertIn('legacy',r.stderr.lower())
        self.assertFalse(out.exists())


if __name__=='__main__': unittest.main()
