import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

try:
    from data_preparation.inventory_batches import inventory, _measure
except ImportError:
    inventory = None


class BatchInventoryTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(inventory, 'read-only batch inventory not implemented')

    def test_identity_labels_protected_exposure_and_cross_batch_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root/'b1'; b = root/'b2'; out=root/'audit'
            pa=a/'ShortSentences/162m/xu/1.wav'
            pb=b/'depth_162m/rec_new/speaker_jia.wav'
            pc=b/'depth_162m/rec_old/speaker_jia.wav'
            x=np.sin(np.arange(64000)*.03).astype('float32')*.1
            for p in [pa,pb,pc]:
                p.parent.mkdir(parents=True,exist_ok=True); sf.write(p,x,16000,subtype='PCM_16')
            pa.with_suffix('.txt').write_text('开始上浮')
            from data_preparation.dataset_config import file_sha256
            protected=root/'protected.jsonl'
            protected.write_text(json.dumps({'audio_sha256':file_sha256(pa),'split':'selection'})+'\n')
            ds=lambda did,path,layout:dict(dataset_id=did,root=str(path),layout=layout,profile=None,
                profile_sha256=None,conditions=[{'condition_id':did+'_162','depth_m':162}],
                protected_manifests=[],history_manifests=[],source_metadata=[])
            d1=ds('heliox_b1',a,'b1_sentences');d1['protected_manifests']=[str(protected)]
            d2=ds('heliox_b2',b,'b2_recordings')
            exp={'datasets':{'heliox_b1':d1,'heliox_b2':d2},'source_fingerprints':{}}
            result=inventory(exp,out)
            rows=[json.loads(x) for x in (out/'inventory.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),3)
            self.assertEqual(len({r['id'] for r in rows}),3)
            self.assertEqual(rows[0]['label_status'],'nonempty_sidecar_unverified')
            self.assertEqual(rows[1]['label_status'],'missing_aligned_sidecar')
            self.assertFalse(any(r['prompt_eligible'] for r in rows))
            self.assertTrue(result['leakage']['cross_dataset_exact_duplicates'])
            self.assertEqual(len(result['leakage']['same_event_candidates']),1)
            self.assertIn('protected_evaluation',rows[0]['usage_blocks'])
            self.assertEqual(file_sha256(pa),file_sha256(pb))
            with self.assertRaises(FileExistsError): inventory(exp,out)

    def test_corrupt_audio_and_source_output_overlap_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); raw=root/'data'; p=raw/'ShortSentences/12m/s/1.wav'
            p.parent.mkdir(parents=True);p.write_bytes(b'broken WAV')
            ds=dict(dataset_id='b3',root=str(raw),layout='b1_sentences',profile=None,
                    conditions=[{'condition_id':'c','depth_m':12}],source_metadata=[],
                    protected_manifests=[],history_manifests=[],profile_sha256=None)
            exp={'datasets':{'b3':ds},'source_fingerprints':{}}
            with self.assertRaises(ValueError): inventory(exp,raw/'outputs')
            result=inventory(exp,root/'audit')
            self.assertEqual(result['datasets']['b3']['decode_errors'],1)

    def test_truncated_readable_wav_must_not_be_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'truncated.wav'; sf.write(p,np.ones(16000)*.1,16000,subtype='PCM_16')
            p.write_bytes(p.read_bytes()[:-1000])
            with self.assertRaises(ValueError): _measure(p)

    def test_pcm32_low_bits_are_not_lost_in_duplicate_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'a.wav';b=Path(tmp)/'b.wav'
            sf.write(a,np.array([1073741824,1073741826],dtype=np.int32),16000,subtype='PCM_32')
            sf.write(b,np.array([1073741825,1073741827],dtype=np.int32),16000,subtype='PCM_32')
            self.assertNotEqual(_measure(a)['pcm_sha256'],_measure(b)['pcm_sha256'])

    def test_unique_depth_candidate_is_not_an_effective_condition_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw=Path(tmp)/'data';p=raw/'ShortSentences/12m/s/1.wav'
            p.parent.mkdir(parents=True);sf.write(p,np.ones(16000)*.1,16000)
            ds=dict(dataset_id='b3',root=str(raw),layout='b1_sentences',profile=None,
                    conditions=[{'condition_id':'c','depth_m':12}],source_metadata=[],
                    protected_manifests=[],history_manifests=[],profile_sha256=None)
            inventory({'datasets':{'b3':ds},'source_fingerprints':{}},Path(tmp)/'audit')
            r=json.loads((Path(tmp)/'audit/inventory.jsonl').read_text())
            self.assertIsNone(r['condition_id'])
            self.assertEqual(r['condition_candidates'],['c'])


if __name__=='__main__': unittest.main()
