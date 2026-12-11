import json
import nibabel as nib
import numpy as np
import pytest
from sinus_vlm import batch
from sinus_vlm.config import APIConfig


@pytest.fixture
def setup_batch(monkeypatch,tmp_path):
    config=APIConfig('fake-secret','https://example.invalid/v1','test-vision')
    monkeypatch.setattr(batch,'load_api_config',lambda path:config)
    ct=tmp_path/'ct.nii';nib.save(nib.Nifti1Image(np.zeros((8,8,8),np.uint8),np.eye(4)),ct)
    return ct,tmp_path/'out'


def fake_run(maps):
    calls=[]
    def run(ct,out,**kwargs):
        index=len(calls);calls.append(dict(out=out,kwargs=kwargs))
        action=maps[index]
        if isinstance(action,Exception): raise action
        out.mkdir()
        data=np.zeros((8,8,8),np.uint8)
        for side,candidate in action.items():
            if side=='left': data[1:3,1:3,1:3]=1
            else: data[5:7,5:7,5:7]=2
        nib.save(nib.Nifti1Image(data,np.diag([1.,1.,2.,1.])),out/'maxillary_mask.nii.gz')
        (out/'selection.json').write_text(json.dumps(dict(provenance=dict(response_id=f'id-{index}',usage={'total_tokens':12}))))
        (out/'vlm_request.json').write_text('{"prompt":"fixed"}')
        return dict(selections=[dict(side=s,candidate_id=i) for s,i in action.items()],
                    missing_sides=[s for s in ('left','right') if s not in action])
    return run,calls


def test_three_repeats_compare_consistency_not_accuracy(setup_batch,monkeypatch):
    ct,out=setup_batch
    run,calls=fake_run([{'left':1,'right':2},{'right':2,'left':1},{'left':1,'right':2}])
    monkeypatch.setattr(batch.pipeline,'run',run)
    result=batch.run_batch(ct,out,allow_upload=True)
    assert len(calls)==3 and result['counts']['success']==3
    assert len(result['pairs'])==3
    assert all(p['candidate_map_equal'] and p['left_dice']==1 and p['right_dice']==1 for p in result['pairs'])
    assert result['side_summary']['left']['volume_ml_mean']==.016
    assert result['kind']=='repeatability_not_accuracy'
    assert all((out/name).exists() for name in ('comparison.json','comparison.csv','runs.csv','comparison_zh.md'))
    assert all((out/name).exists() for name in ('batch_summary.json','batch_attempts.csv','batch_pairs.csv','batch_summary.md'))
    assert all(a['status']=='success' and a['output_dir']==f"run_{a['run']:02d}" for a in result['attempts'])
    assert 'fake-secret' not in (out/'comparison.json').read_text()


def test_absent_side_null_and_one_sided_difference(setup_batch,monkeypatch):
    ct,out=setup_batch
    run,_=fake_run([{'left':1},{'left':1},{'left':1,'right':2}])
    monkeypatch.setattr(batch.pipeline,'run',run)
    result=batch.run_batch(ct,out,allow_upload=True)
    assert result['counts']['partial']==2
    assert result['counts']['success']==3
    pair=result['pairs'][0]
    assert pair['right_dice'] is None and pair['right_candidate_agreement'] is None
    assert result['pairs'][1]['right_dice']==0
    assert result['side_summary']['right']['candidate_agreement_rate']==0


@pytest.mark.parametrize('code',[401,403,429])
def test_terminal_api_failures_skip_remaining_calls(setup_batch,monkeypatch,code):
    ct,out=setup_batch
    run,calls=fake_run([RuntimeError(f'VLM server returned HTTP {code}; fake-secret')])
    monkeypatch.setattr(batch.pipeline,'run',run)
    result=batch.run_batch(ct,out,allow_upload=True)
    assert len(calls)==1
    assert result['counts']['failed']==1 and result['counts']['skipped']==2
    assert len(result['attempts'])==3
    assert result['pairs']==[]
    assert 'fake-secret' not in (out/'comparison.json').read_text()


def test_transient_failure_is_counted_without_retry(setup_batch,monkeypatch):
    ct,out=setup_batch
    run,calls=fake_run([{'left':1,'right':2},RuntimeError('HTTP 500'),{'left':1,'right':2}])
    monkeypatch.setattr(batch.pipeline,'run',run)
    result=batch.run_batch(ct,out,allow_upload=True)
    assert len(calls)==3 and result['counts']['failed']==1
    assert len(result['pairs'])==1 and result['pairs'][0]['run_b']==3


def test_grid_mismatch_not_silently_resampled(tmp_path):
    a=tmp_path/'a.nii';b=tmp_path/'b.nii'
    nib.save(nib.Nifti1Image(np.zeros((3,3,3),np.uint8),np.eye(4)),a)
    nib.save(nib.Nifti1Image(np.zeros((3,3,3),np.uint8),np.diag([2.,1.,1.,1.])),b)
    result=batch.compare_masks(a,b)
    assert not result['comparable'] and result['left_dice'] is None


def test_abstention_is_counted_and_next_attempt_continues(setup_batch,monkeypatch):
    ct,out=setup_batch
    run,calls=fake_run([{'left':1,'right':2}]*3)
    def wrapper(ct,path,**kwargs):
        if path.name=='run_02':
            path.mkdir();(path/'status.json').write_text('{"status":"abstained"}')
            raise ValueError('No candidate selected')
        return run(ct,path,**kwargs)
    monkeypatch.setattr(batch.pipeline,'run',wrapper)
    result=batch.run_batch(ct,out,allow_upload=True)
    assert result['counts']['abstained']==1 and result['counts']['success']==2
    assert result['pairs'][0]['run_a']==1 and result['pairs'][0]['run_b']==3


@pytest.mark.parametrize('repeats',[0,11,True])
def test_repeat_limits_before_config_or_ct_access(tmp_path,repeats):
    with pytest.raises(ValueError,match='repeats'):
        batch.run_batch('missing.nii',tmp_path/'out',repeats=repeats,allow_upload=True)


def test_requires_explicit_upload(tmp_path):
    with pytest.raises(ValueError,match='allow-upload'):
        batch.run_batch('missing.nii',tmp_path/'out')
