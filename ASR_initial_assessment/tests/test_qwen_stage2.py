import pytest


def test_restricted_accuracy_audit_does_not_enable_ranking():
    from benchmark.runner import PROJECT,FROZEN,DATA
    from benchmark.dataset import load_manifest
    from scripts.summarize_results import verify_experiment
    path=PROJECT/'results/qwen3_asr_0_6b/benchmark/heliox1_benchmark_v1/bf16_v1'
    if not path.exists():pytest.skip('historical record not present')
    rows=load_manifest(FROZEN,DATA)
    with pytest.raises(ValueError,match='comparability'):
        verify_experiment(path,'qwen3_asr_0_6b',FROZEN,rows)
    s,obs,_=verify_experiment(path,'qwen3_asr_0_6b',FROZEN,rows,require_comparable=False)
    assert s['comparable'] is False and len(obs)==3
    assert all(len(o)==391 for o in obs)


def test_observer_preserves_generation_and_restores_methods():
    from types import SimpleNamespace
    import torch
    import numpy as np
    from scripts.diagnose_qwen_generation import GenerationObserver
    calls=[]
    output=SimpleNamespace(sequences=torch.tensor([[1,2,7,9]]))
    def generate(**kwargs):calls.append(kwargs);return output
    model=SimpleNamespace(generate=generate,generation_config=SimpleNamespace(eos_token_id=[9]))
    tokenizer=SimpleNamespace(decode=lambda ids,**kw:'原始<eos>')
    engine=SimpleNamespace(model=model,processor=SimpleNamespace(tokenizer=tokenizer),max_new_tokens=1024)
    def infer(contexts,wavs,languages):
        result=engine.model.generate(input_ids=torch.tensor([[1,2]]),max_new_tokens=1024)
        assert result is output
        return ['原始']
    engine._infer_asr=infer
    with GenerationObserver(engine) as observer:
        assert engine._infer_asr([''],[np.zeros(813288,dtype=np.float32)],['Chinese'])==['原始']
        evidence=observer.calls[0]
        assert evidence['chunks'][0]['samples']==813288
        token=evidence['generations'][0]['outputs'][0]
        assert token['generated_tokens']==2 and token['termination']=='eos'
        assert token['token_cap_reached'] is False
        assert calls[0]['max_new_tokens']==1024
    assert engine.model.generate is generate and engine._infer_asr is infer


@pytest.mark.parametrize('model_id',['Qwen/Qwen3-ASR-0.6B','Qwen/Qwen3-ASR-1.7B'])
def test_shared_adapter_local_snapshot_and_bf16(monkeypatch,tmp_path,model_id):
    import hashlib,sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch
    from benchmark.adapters.qwen3_asr import Qwen3ASRAdapter
    model=Mock();model.eval.return_value=model
    model.parameters.return_value=[SimpleNamespace(dtype=torch.bfloat16,device=torch.device('cuda:0'),numel=lambda:42)]
    model.config._attn_implementation='sdpa';model.generation_config.to_dict.return_value={}
    engine=SimpleNamespace(model=model)
    factory=Mock(return_value=engine)
    monkeypatch.setitem(sys.modules,'qwen_asr',SimpleNamespace(Qwen3ASRModel=SimpleNamespace(from_pretrained=factory)))
    (tmp_path/'config.json').write_text('{}')
    cfg=dict(checkpoint_id=model_id,requested_precision='bf16',device='cuda:0',batch_size=1,language='zh',task='transcribe',decoding=dict(do_sample=False,num_beams=1,max_inference_batch_size=1,max_new_tokens=1024),local_model_path=str(tmp_path),asset_sha256={'config.json':hashlib.sha256(b'{}').hexdigest()},revision='fixed')
    a=Qwen3ASRAdapter();r=a.load(cfg)
    assert r['parameter_count']==42
    assert factory.call_args.args==(str(tmp_path),)
    assert factory.call_args.kwargs['local_files_only'] is True
    assert factory.call_args.kwargs['max_new_tokens']==1024
    assert factory.call_args.kwargs['dtype']==torch.bfloat16
    assert factory.call_args.kwargs['attn_implementation']=='sdpa'
    assert model.generation_config.do_sample is False
    with pytest.raises(RuntimeError,match='already loaded'):a.load(cfg)


def test_accuracy_only_provenance_never_enters_main_table(tmp_path,monkeypatch):
    import json,csv,yaml
    from scripts import summarize_results as report
    key='qwen3_asr_0_6b'
    source=report.PROJECT/'results'/key/'benchmark'/report.FROZEN.stem/'bf16_v1'
    if not source.exists():pytest.skip('historical record not present')
    target=tmp_path/key/'benchmark'/report.FROZEN.stem/'bf16_v1'
    target.parent.mkdir(parents=True);target.symlink_to(source,target_is_directory=True)
    registry=yaml.safe_load((report.PROJECT/'config/model_registry.yaml').read_text())
    registry['models']={key:registry['models'][key]}
    reg=tmp_path/'registry.yaml';reg.write_text(yaml.safe_dump(registry))
    monkeypatch.setattr(report,'figures',lambda path,*args:path.mkdir())
    out=report.generate(tmp_path,reg,{})
    entry=json.loads((out/'sources.json').read_text())[key]
    assert entry['status']=='excluded' and entry['accuracy_status']=='verified_from_raw_records'
    assert entry['efficiency_ranked'] is False
    with (out/'model_comparison.csv').open() as f:row=next(csv.DictReader(f))
    assert row[report.HEADER[2]]==''
    with (out/'accuracy_only_diagnostics.csv').open() as f:row=next(csv.DictReader(f))
    assert row['efficiency_status']=='pending_comparability_acceptance'


def test_candidate_preserves_formal_decoder_and_complete_assets():
    import yaml,json
    from benchmark.runner import PROJECT
    path=PROJECT/'development/qwen3_asr_1_7b_candidate.yaml'
    if not path.exists():pytest.skip('candidate not prepared')
    candidate=yaml.safe_load(path.read_text())['models']['qwen3_asr_1_7b']
    formal=yaml.safe_load((PROJECT/'results/qwen3_asr_0_6b/benchmark/heliox1_benchmark_v1/bf16_v1/resolved_config.yaml').read_text())['model']
    for key in ('decoding','backend','requested_precision','attention_implementation','device','batch_size','language','task','quantization'):
        assert candidate[key]==formal[key]
    files=candidate['asset_sha256']
    assert {'config.json','generation_config.json','preprocessor_config.json','tokenizer_config.json','chat_template.json','vocab.json','merges.txt','model.safetensors.index.json'}<=set(files)
    from pathlib import Path
    index=json.loads((Path(candidate['local_model_path'])/'model.safetensors.index.json').read_text())
    assert set(index['weight_map'].values())<=set(files)
