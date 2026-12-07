import copy
import json
from pathlib import Path
import tempfile
import unittest

try:
    from data_preparation import dataset_config as config
except ImportError:
    config = None

ROOT = Path(__file__).resolve().parents[1]


class DatasetConfigTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(config, 'S1 dataset config loader is not implemented')

    def test_independent_and_joint_selection(self):
        for name, ids in [('b1', ['heliox_b1']), ('b2', ['heliox_b2']),
                          ('b1_b2', ['heliox_b1', 'heliox_b2'])]:
            exp = config.load_experiment(ROOT / f'configs/experiments/{name}.yaml')
            self.assertEqual(list(exp['datasets']), ids)
            self.assertTrue(exp['source_fingerprints'])

    def test_same_depth_never_inherits_other_batch(self):
        exp = config.load_experiment(ROOT / 'configs/experiments/b1_b2.yaml')
        b1 = config.resolve_gas(exp['datasets']['heliox_b1'], 'b1_legacy_162m', 162)
        b2 = config.resolve_gas(exp['datasets']['heliox_b2'], 'b2_capture_162m', 162)
        self.assertAlmostEqual(b1['helium_fraction'], .971)
        self.assertIsNone(b2['helium_fraction'])
        self.assertIsNone(b2['profile_id'])
        with self.assertRaises(ValueError):
            config.resolve_gas(exp['datasets']['heliox_b2'], 'b1_legacy_162m', 162)
        with self.assertRaises(ValueError):
            config.resolve_gas(exp['datasets']['heliox_b1'], None, 162)

    def test_legacy_precision_and_original_payload_preserved(self):
        exp = config.load_experiment(ROOT / 'configs/experiments/b1.yaml')
        profile = exp['datasets']['heliox_b1']['profile']
        legacy = json.loads(profile['source']['legacy_payload_text'])
        self.assertEqual(len(legacy), 10)
        self.assertEqual(legacy[0]['氦浓度'], '97.80%')
        from decimal import Decimal
        records = {r['depth_m']: r for r in profile['conditions']}
        for old in legacy:
            new = records[old['深度(m)']]
            self.assertEqual(Decimal(str(new['oxygen_fraction'])), Decimal(old['氧浓度'][:-1])/100)
            self.assertEqual(Decimal(str(new['helium_fraction'])), Decimal(old['氦浓度'][:-1])/100)
            self.assertIsNone(new['nitrogen_fraction'])
            self.assertFalse(new['measured_verified'])

    def test_physics_requires_missing_fields_verification_and_calibration(self):
        exp = config.load_experiment(ROOT / 'configs/experiments/b1_b2.yaml')
        gas = config.resolve_gas(exp['datasets']['heliox_b2'], 'b2_capture_162m', 162)
        for module in ['text_augmentation', 'tts_clone', 'audio_augmentation', 'depth_analysis']:
            config.require_parameters(gas, module)
        with self.assertRaises(ValueError):
            config.require_parameters(gas, 'physical_simulation')
        with self.assertRaises(ValueError):
            config.require_parameters(gas, 'unknown_simulator')
        gas.update(oxygen_fraction=.2, helium_fraction=.8, nitrogen_fraction=0,
                   pressure_mpa=1., temperature_c=30., measured_verified=True,
                   profile_id='real_v1', profile_sha256='a'*64)
        cal = dict(dataset_id='heliox_b2', profile_id='real_v1', profile_sha256='a'*64,
                   condition_ids=['b2_capture_162m'], depth_range_m=[0,200], verified=True,
                   parameter_ranges=dict(oxygen_fraction=[.1,.3],helium_fraction=[.7,.9],
                       nitrogen_fraction=[0,0],pressure_mpa=[.5,2],temperature_c=[20,35]))
        config.require_parameters(gas, 'physical_simulation', cal)
        cal['depth_range_m'] = [0,130]
        with self.assertRaises(ValueError):
            config.require_parameters(gas, 'physical_simulation', cal)

    def test_physical_parameters_cannot_exceed_calibrated_pressure(self):
        gas=dict(dataset_id='b2',condition_id='c',depth_m=100,profile_id='v',profile_sha256='a'*64,
                 oxygen_fraction=.2,helium_fraction=.8,nitrogen_fraction=0,pressure_mpa=3,
                 temperature_c=30,measured_verified=True)
        cal=dict(dataset_id='b2',profile_id='v',profile_sha256='a'*64,condition_ids=['c'],
                 depth_range_m=[0,130],verified=True,parameter_ranges=dict(oxygen_fraction=[.1,.3],
                 helium_fraction=[.7,.9],nitrogen_fraction=[0,0],pressure_mpa=[.5,2],temperature_c=[20,35]))
        with self.assertRaises(ValueError): config.require_parameters(gas,'physical_simulation',cal)
        cal.pop('parameter_ranges')
        with self.assertRaises(ValueError): config.require_parameters(gas,'physical_simulation',cal)

    def test_condition_lookup_not_depth_lookup_and_profile_binding(self):
        exp = config.load_experiment(ROOT / 'configs/experiments/b1.yaml')
        ds = copy.deepcopy(exp['datasets']['heliox_b1'])
        r = copy.deepcopy(ds['profile']['conditions'][0])
        r['condition_id'] = 'second_capture'; r['helium_fraction'] = .95
        ds['profile']['conditions'].append(r)
        a = config.resolve_gas(ds, 'b1_legacy_221m', 221)
        b = config.resolve_gas(ds, 'second_capture', 221)
        self.assertNotEqual(a['helium_fraction'], b['helium_fraction'])
        with self.assertRaises(ValueError):
            config.resolve_gas(ds, 'second_capture', 130)
        ds['profile']['dataset_id'] = 'heliox_b2'
        with self.assertRaises(ValueError):
            config.resolve_gas(ds, 'second_capture', 221)

    def test_bad_fractions_and_duplicate_conditions_rejected(self):
        exp = config.load_experiment(ROOT / 'configs/experiments/b1.yaml')
        profile = copy.deepcopy(exp['datasets']['heliox_b1']['profile'])
        profile['conditions'][0]['oxygen_fraction'] = float('nan')
        with self.assertRaises(ValueError): config.validate_profile(profile, 'heliox_b1')
        profile['conditions'][0]['oxygen_fraction'] = .5
        with self.assertRaises(ValueError): config.validate_profile(profile, 'heliox_b1')
        profile['conditions'][0]['oxygen_fraction'] = .0219
        profile['conditions'].append(copy.deepcopy(profile['conditions'][0]))
        with self.assertRaises(ValueError): config.validate_profile(profile, 'heliox_b1')

    def test_third_batch_requires_no_loader_code_change(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            ds = dict(schema_version=1, dataset_id='heliox_b3', root=str(p/'data'),
                      layout='b2_recordings', gas_profile=None, conditions=[],
                      protected_manifests=[], history_manifests=[])
            (p/'b3.yaml').write_text(yaml.safe_dump(ds))
            (p/'experiment.yaml').write_text(yaml.safe_dump(dict(schema_version=1,datasets=['b3.yaml'])))
            exp = config.load_experiment(p/'experiment.yaml')
            self.assertEqual(list(exp['datasets']), ['heliox_b3'])


if __name__ == '__main__': unittest.main()
