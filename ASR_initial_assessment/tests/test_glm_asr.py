from unittest.mock import Mock
import numpy as np
import pytest
import torch


class Batch(dict):
    @property
    def input_ids(self):return self['input_ids']
    def to(self,*args,**kwargs):return self


def adapter():
    from benchmark.adapters.glm_asr import GLMASRAdapter
    a=GLMASRAdapter();a.device='cpu';a.dtype=torch.bfloat16;a.max_audio_samples=630*16000
    a.processor=Mock();a.model=Mock();a.decoding={'do_sample':False,'num_beams':1,'max_new_tokens':500}
    a.processor.apply_transcription_request.return_value=Batch(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.ones(1,3,dtype=torch.long))
    a.model.generate.return_value=torch.tensor([[1,2,3,4,5]])
    a.processor.batch_decode.return_value=[' 開水 ']
    return a


def test_native_request_preserves_whole_wave_and_excludes_prompt_tokens():
    a=adapter();w=np.ones(813288,dtype=np.float32)*.25
    assert a.transcribe(w,16000)=='開水' and a.raw_text==' 開水 '
    passed=a.processor.apply_transcription_request.call_args.args[0]
    assert passed.size==w.size and not np.shares_memory(passed,w)
    kw=a.processor.apply_transcription_request.call_args.kwargs
    assert kw=={'sampling_rate':16000,'return_tensors':'pt'}
    assert a.processor.batch_decode.call_args.args[0].tolist()==[[4,5]]
    assert a.model.generate.call_args.kwargs['max_new_tokens']==500


def test_no_silent_truncation_and_oom_propagation():
    a=adapter();a.max_audio_samples=1000
    with pytest.raises(ValueError,match='truncate'):a.transcribe(np.zeros(1001,dtype=np.float32),16000)
    a.model.generate.side_effect=torch.cuda.OutOfMemoryError('fixture')
    with pytest.raises(torch.cuda.OutOfMemoryError):a.transcribe(np.zeros(1000,dtype=np.float32),16000)


def test_invalid_audio_and_legal_empty_output():
    a=adapter()
    for w,sr in [(np.zeros((100,1),dtype=np.float32),16000),(np.zeros(100,dtype=np.float32),8000),(np.array([np.nan],dtype=np.float32),16000)]:
        with pytest.raises(ValueError):a.transcribe(w,sr)
    a.processor.batch_decode.return_value=['']
    assert a.transcribe(np.zeros(100,dtype=np.float32),16000)==''
    a.processor.batch_decode.return_value=[]
    with pytest.raises(ValueError):a.transcribe(np.zeros(100,dtype=np.float32),16000)
