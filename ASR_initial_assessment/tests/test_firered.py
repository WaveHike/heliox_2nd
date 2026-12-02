from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
import torch


def adapter_fixture():
    from benchmark.adapters.firered import FireRedAdapter
    a=FireRedAdapter();a.device='cpu'
    a.decoding=dict(beam_size=3,nbest=1,decode_max_len=0,softmax_smoothing=1.25,length_penalty=0.6,eos_penalty=1.0)
    a.engine=SimpleNamespace(feat_extractor=Mock(return_value=(torch.zeros(1,5081,80),torch.tensor([5081]),[50.8305],['x'],['x'])),model=Mock(),tokenizer=Mock())
    a.engine.model.transcribe.return_value=[[{'yseq':torch.tensor([4,5]),'confidence':torch.tensor(.9)}]]
    a.engine.tokenizer.detokenize.return_value='開水<sil>'
    return a


def test_complete_pcm_native_frontend_and_text():
    a=adapter_fixture();w=np.full(813288,0.25,dtype=np.float32)
    assert a.transcribe(w,16000)=='開水'
    native=a.engine.feat_extractor.call_args.args[0][0]
    assert native[0]==16000 and len(native[1])==len(w)
    assert np.all(native[1]==8192) and np.all(w==.25)
    assert a.raw_text=='開水<sil>'
    assert a.last_diagnostics['feature_frames']==5081


def test_bad_audio_and_native_failure_propagate():
    a=adapter_fixture()
    for w,sr in [(np.zeros(5,dtype=np.float32),8000),(np.zeros((5,1),dtype=np.float32),16000),(np.zeros(5,dtype=np.int16),16000)]:
        with pytest.raises(ValueError):a.transcribe(w,sr)
    a.engine.model.transcribe.side_effect=torch.cuda.OutOfMemoryError('test')
    with pytest.raises(torch.cuda.OutOfMemoryError):a.transcribe(np.zeros(813288,dtype=np.float32),16000)


def test_empty_is_valid_but_missing_audio_is_not():
    a=adapter_fixture();a.engine.tokenizer.detokenize.return_value=''
    a.engine.model.transcribe.return_value=[[{'yseq':torch.tensor([],dtype=torch.long)}]]
    assert a.transcribe(np.zeros(813288,dtype=np.float32),16000)==''
    a.engine.feat_extractor.return_value=(torch.zeros(1,5080,80),torch.tensor([5080]),[],[],[])
    with pytest.raises(RuntimeError,match='truncated'):a.transcribe(np.zeros(813288,dtype=np.float32),16000)


def test_asset_and_source_integrity(tmp_path):
    import hashlib
    from benchmark.adapters.firered import verify_files
    (tmp_path/'file').write_bytes(b'pinned')
    verify_files(tmp_path,{'file':hashlib.sha256(b'pinned').hexdigest()})
    (tmp_path/'file').write_bytes(b'changed')
    with pytest.raises(ValueError,match='SHA-256'):verify_files(tmp_path,{'file':hashlib.sha256(b'pinned').hexdigest()})
    with pytest.raises(ValueError,match='inventory'):verify_files(tmp_path,{})
