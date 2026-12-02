from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
import torch


def fixture_adapter():
    from benchmark.adapters.fun_nano import FunNanoAdapter
    a=FunNanoAdapter();a.engine=Mock();a.options=dict(device='cpu',language='中文',itn=True,hotwords=[],max_length=512,llm_dtype='fp32',llm_kwargs={'do_sample':False,'num_beams':1})
    a.engine.inference.return_value=([{'text':' 開水 ','text_tn':'discard'}],{})
    return a


def test_whole_wave_and_native_controls():
    a=fixture_adapter();w=np.full(813288,.25,dtype=np.float32)
    assert a.transcribe(w,16000)=='開水' and a.raw_text==' 開水 '
    kw=a.engine.inference.call_args.kwargs
    assert kw['data_in'][0].shape==(813288,) and torch.all(kw['data_in'][0]==.25)
    assert kw['data_in'][0].data_ptr()!=torch.from_numpy(w).data_ptr()
    assert kw['hotwords']==[] and kw['language']=='中文'
    assert kw['max_length']==512 and kw['llm_kwargs']=={'do_sample':False,'num_beams':1}


def test_empty_and_exception_are_distinct():
    a=fixture_adapter();w=np.zeros(1000,dtype=np.float32)
    a.engine.inference.return_value=([{'text':''}],{})
    assert a.transcribe(w,16000)==''
    a.engine.inference.side_effect=torch.cuda.OutOfMemoryError('fixture')
    with pytest.raises(torch.cuda.OutOfMemoryError):a.transcribe(w,16000)


def test_reject_invalid_audio_and_invalid_result():
    a=fixture_adapter()
    for w,sr in [(np.zeros(100,dtype=np.float32),8000),(np.zeros((100,1),dtype=np.float32),16000),(np.array([np.nan],dtype=np.float32),16000)]:
        with pytest.raises(ValueError):a.transcribe(w,sr)
    a.engine.inference.return_value=([],{})
    with pytest.raises(ValueError):a.transcribe(np.zeros(1000,dtype=np.float32),16000)


def test_checkpoint_audit_handles_tied_parameters_and_missing_weights():
    from benchmark.adapters.fun_nano import audit_loaded_parameters
    model=torch.nn.Module();model.a=torch.nn.Linear(2,2,bias=False);model.b=torch.nn.Linear(2,2,bias=False)
    with pytest.raises(RuntimeError,match='uninitialized'):audit_loaded_parameters(model,{'a.weight'})
    model.b.weight=model.a.weight
    audit=audit_loaded_parameters(model,{'a.weight'})
    assert audit['missing_parameter_groups']==0 and audit['unique_parameter_groups']==1


def test_sample_rate_is_owned_by_native_frontend():
    a=fixture_adapter();a.options['fs']=16000
    a.transcribe(np.zeros(1000,dtype=np.float32),16000)
    assert 'fs' not in a.engine.inference.call_args.kwargs


def test_absent_history_is_not_passed_as_none():
    a=fixture_adapter();a.options['prev_text']=None
    a.transcribe(np.zeros(1000,dtype=np.float32),16000)
    assert 'prev_text' not in a.engine.inference.call_args.kwargs
