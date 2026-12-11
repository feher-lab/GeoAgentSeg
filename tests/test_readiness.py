import json
import nibabel as nib
import numpy as np
import pytest
from sinus_vlm.jobs import JobRequest
from sinus_vlm.readiness import inspect_ct_header,assess_readiness


def ct_file(tmp_path,shape=(8,8,8),units='mm'):
    p=tmp_path/'ct.nii'
    image=nib.Nifti1Image(np.zeros(shape,np.float32),np.eye(4));image.header.set_xyzt_units(units)
    nib.save(image,p);return p


def test_readiness_is_local_and_reports_every_missing_step(tmp_path):
    result=assess_readiness(JobRequest(str(tmp_path/'missing.nii')),configuration_ready=False,busy=True)
    assert not result['ready']
    byid={row['id']:row for row in result['checks']}
    assert not byid['ct']['ok'] and not byid['api']['ok']
    assert not byid['consent']['ok'] and not byid['idle']['ok']


@pytest.mark.parametrize('shape',[(8,8,8),(8,8,8,1)])
def test_header_accepts_3d_or_singleton_4d_without_reading_all_voxels(tmp_path,shape,monkeypatch):
    p=ct_file(tmp_path,shape)
    monkeypatch.setattr(nib.Nifti1Image,'get_fdata',lambda *a,**k:pytest.fail('Preflight cannot load full CT'))
    assert inspect_ct_header(p)['shape']==[8,8,8]


@pytest.mark.parametrize('kind',['corrupt','multiframe','units'])
def test_bad_ct_is_rejected_before_job_submission(tmp_path,kind):
    p=ct_file(tmp_path,(8,8,8,2) if kind=='multiframe' else (8,8,8),'unknown' if kind=='units' else 'mm')
    if kind=='corrupt':p.write_bytes(b'not-a-nifti')
    with pytest.raises(ValueError):inspect_ct_header(p)


def test_prepare_ready_without_any_key(tmp_path):
    result=assess_readiness(JobRequest(str(ct_file(tmp_path)),mode='prepare'),configuration_ready=False)
    assert result['ready'] and not any(row['id']=='api' for row in result['checks'])


def test_api_ready_does_not_claim_network_or_quota_were_verified(tmp_path):
    cfg=tmp_path/'api.json';cfg.write_text(json.dumps(dict(api_key='fake-readiness-key',
        base_url='https://example.invalid/v1',model='test-vision')),encoding='utf-8')
    result=assess_readiness(JobRequest(str(ct_file(tmp_path)),config_file=str(cfg),allow_upload=True))
    assert result['ready']
    assert 'fake-readiness-key' not in json.dumps(result)
    detail=next(row for row in result['checks'] if row['id']=='api')['detail']
    assert '网络/额度' in detail and '确认' in detail
