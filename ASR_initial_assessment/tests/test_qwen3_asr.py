from unittest.mock import Mock
from types import SimpleNamespace
import numpy as np
import pytest


def test_complete_waveform_and_raw_text():
    from benchmark.adapters.qwen3_asr import Qwen3ASRAdapter
    a = Qwen3ASRAdapter()
    a.engine = Mock()
    a.engine.transcribe.return_value = [SimpleNamespace(text=' 開水 ', language='Chinese')]
    w = np.zeros(813288, dtype=np.float32)
    assert a.transcribe(w,16000) == '開水'
    assert a.raw_text == ' 開水 '
    args = a.engine.transcribe.call_args.kwargs
    assert args['audio'][0].size == w.size
    assert not np.shares_memory(args['audio'][0],w)
    assert args['context'] == '' and args['language'] == 'Chinese'
    for bad, rate in [(w,8000),(w[:,None],16000),(w.astype('int16'),16000)]:
        with pytest.raises(ValueError): a.transcribe(bad,rate)


def test_software_opt_in_keeps_hardware_strict():
    from scripts.summarize_results import comparison_conditions
    env = dict(gpu_name='A40',gpu_uuid='GPU-a',gpu_total_memory_mib=46068,driver='575',cuda_build='11.8',python='3.8',packages={'torch':'2.4'})
    newer = dict(env,cuda_build='12.8',python='3.10',packages={'torch':'2.11'})
    assert comparison_conditions(env,['x'],True) == comparison_conditions(newer,['x'],True)
    assert comparison_conditions(env,['x'],False) != comparison_conditions(newer,['x'],False)
    assert comparison_conditions(env,['x'],True) != comparison_conditions(dict(newer,gpu_uuid='GPU-b'),['x'],True)
    assert comparison_conditions(env,['x'],True) != comparison_conditions(newer,['y'],True)


def test_empty_valid_output_and_bad_output():
    from benchmark.adapters.qwen3_asr import Qwen3ASRAdapter
    a=Qwen3ASRAdapter(); a.engine=Mock()
    w=np.zeros(100,dtype=np.float32)
    a.engine.transcribe.return_value=[SimpleNamespace(text='',language='')]
    assert a.transcribe(w,16000)==''
    a.engine.transcribe.return_value=[]
    with pytest.raises(TypeError): a.transcribe(w,16000)
    for w in [np.array([],dtype=np.float32),np.array([np.nan],dtype=np.float32)]:
        with pytest.raises(ValueError):a.transcribe(w,16000)


def test_pcm_copy_prevents_backend_mutation():
    from benchmark.adapters.qwen3_asr import Qwen3ASRAdapter
    a=Qwen3ASRAdapter();a.engine=Mock();w=np.ones(100,dtype=np.float32)
    def mutate(**kw):
        kw['audio'][0][:]=0
        return [SimpleNamespace(text='氦氧',language='Chinese')]
    a.engine.transcribe.side_effect=mutate
    assert a.transcribe(w,16000)=='氦氧'
    assert np.all(w==1)


def test_legacy_population_std_matches_archive():
    from benchmark.result_io import pstdev
    assert pstdev([0.02304880412729158,0.023387210347820934,0.023593804614807826])==0.0002246541768629582
