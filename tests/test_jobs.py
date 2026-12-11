import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import nibabel as nib
import numpy as np
from sinus_vlm import jobs,pipeline,worker


def request(tmp_path):
    ct=tmp_path/'ct.nii'
    image=nib.Nifti1Image(np.zeros((8,8,8),np.float32),np.eye(4));image.header.set_xyzt_units('mm')
    nib.save(image,ct)
    cfg=tmp_path/'api.json'
    cfg.write_text(json.dumps(dict(api_key='fake-job-key',base_url='https://example.invalid/v1',
        model='vision',provider='openai')),encoding='utf-8')
    return jobs.JobRequest(str(ct),config_file=str(cfg),allow_upload=True)


def submit_fake(tmp_path,monkeypatch):
    captured={}
    def popen(args,**kwargs):
        captured['args']=args;captured['kwargs']=kwargs
        return SimpleNamespace(pid=987654)
    monkeypatch.setattr(jobs.subprocess,'Popen',popen)
    monkeypatch.setattr(jobs,'_pid_running',lambda pid:True)
    r=request(tmp_path)
    path=jobs.launch_job(r,tmp_path/'results')
    return r,path,captured


def test_background_submission_has_no_key_in_payload_or_command(tmp_path,monkeypatch):
    r,path,captured=submit_fake(tmp_path,monkeypatch)
    assert 'fake-job-key' not in json.dumps(captured['args'])
    assert 'fake-job-key' not in (path/'request.json').read_text(encoding='utf-8')
    assert 'fake-job-key' not in (path/'job.json').read_text(encoding='utf-8')
    assert jobs.read_job(path)['status']=='queued'
    with pytest.raises(ValueError,match='已有分割任务'): jobs.launch_job(r,tmp_path/'results')


def test_worker_completes_and_records_progress(tmp_path,monkeypatch):
    r,path,_=submit_fake(tmp_path,monkeypatch)
    def run(ct,out,**kwargs):
        Path(out).mkdir()
        kwargs['progress_callback'](dict(phase='segmenting',progress=.7,message='测试分割中'))
        return dict(missing_sides=[])
    monkeypatch.setattr(pipeline,'run',run)
    state=worker.execute_job(path)
    assert state['status']=='completed' and state['progress']==1
    assert state['result_dir']==str(path/'result')
    assert jobs.read_job(path)['status']=='completed'


def test_worker_redacts_key_in_failures(tmp_path,monkeypatch):
    _,path,_=submit_fake(tmp_path,monkeypatch)
    def run(*args,**kwargs): raise RuntimeError('server echoed fake-job-key')
    monkeypatch.setattr(pipeline,'run',run)
    state=worker.execute_job(path)
    assert state['status']=='failed'
    assert 'fake-job-key' not in (path/'job.json').read_text(encoding='utf-8')
    assert '[REDACTED]' in state['message']


def test_stale_process_recovers_as_failure(tmp_path,monkeypatch):
    _,path,_=submit_fake(tmp_path,monkeypatch)
    import os,time
    old=time.time()-60;os.utime(path/'job.json',(old,old))
    monkeypatch.setattr(jobs,'_pid_running',lambda pid:False)
    assert jobs.read_job(path)['status']=='failed'


def test_invalid_request_never_launches(tmp_path,monkeypatch):
    root=tmp_path/'results'
    with pytest.raises(ValueError,match='CT 文件不存在'):
        jobs.launch_job(jobs.JobRequest(str(tmp_path/'missing.nii')),root)
    assert not root.exists()


def test_cmd_runs_are_discovered_from_the_same_engine_journal(tmp_path):
    from sinus_vlm.audit import RunAudit
    output=tmp_path/'results'/'CLI_example'
    journal=RunAudit(output,run_metadata=dict(parameters=dict(ct='ct.nii',intensity_offset=-1000,mode='prepare'),
        process_id=123,api=None))
    journal.finish('completed')
    rows=jobs.list_jobs(tmp_path/'results')
    assert len(rows)==1 and rows[0]['source']=='cmd' and rows[0]['status']=='completed'
    assert jobs.read_job(output)['request']['ct']=='ct.nii'


def test_changed_provider_config_stops_before_api(tmp_path,monkeypatch):
    r,path,_=submit_fake(tmp_path,monkeypatch)
    cfg=Path(r.config_file);value=json.loads(cfg.read_text());value['model']='changed'
    cfg.write_text(json.dumps(value),encoding='utf-8')
    def run(*args,**kwargs): pytest.fail('must not invoke segmentation after config change')
    monkeypatch.setattr(pipeline,'run',run)
    assert worker.execute_job(path)['status']=='failed'


def test_changed_key_with_same_model_is_detected_before_api(tmp_path,monkeypatch):
    r,path,_=submit_fake(tmp_path,monkeypatch)
    cfg=Path(r.config_file);value=json.loads(cfg.read_text());value['api_key']='fake-new-key'
    cfg.write_text(json.dumps(value),encoding='utf-8')
    monkeypatch.setattr(pipeline,'run',lambda *a,**k:pytest.fail('Must not run changed credentials'))
    state=worker.execute_job(path)
    assert state['status']=='failed' and '配置已改变' in state['message']
    assert 'fake-new-key' not in (path/'job.json').read_text(encoding='utf-8')
