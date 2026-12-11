"""Synthetic CT + fake commercial transport exercise extensibility and journals."""
import hashlib
import json
from pathlib import Path
import pytest

from sinus_vlm import config,vlm
from sinus_vlm.pipeline import run
from test_api import config_file
from test_pipeline import phantom


def fake_transport(calls,*,invalid_review=False,on_identifier=None):
    def post(url,body,key,timeout):
        prompt=body['messages'][0]['content'][0]['text']
        calls.append(dict(prompt=prompt,model=body['model'],key=key))
        if prompt.startswith(('LOCAL MAXILLARY','CONTINUOUS MAXILLARY','CUSTOM MAXILLARY')):
            value=dict(edits=[],assessment='Keep boundary. '+key,limitations='Synthetic only.')
        else:
            candidates=json.loads(prompt.split('Candidate table:\n',1)[1])
            choices=[dict(side='left' if c['center_voxel'][0]<32 else 'right',candidate_id=c['id']) for c in candidates]
            if prompt.startswith('MAXILLARY MASK REVIEW AGENT'):
                value=dict(verdicts=[dict(side=s['side'],candidate_id=s['candidate_id'],structure='maxillary_air',
                    decision='accept',purity='isolated',contamination=['invalid-label'] if invalid_review else [],
                    evidence=dict(axial='synthetic',coronal='synthetic',sagittal='synthetic'),reason='test') for s in choices],
                    limitations='Synthetic only.')
            else:
                value=dict(selections=choices,limitations='Synthetic only.')
                if on_identifier:on_identifier()
        return dict(id=f'fake-response-{len(calls)}',model=body['model'],usage={'total_tokens':2},
            choices=[dict(message=dict(content=json.dumps(value)),finish_reason='stop')])
    return post


def test_custom_agent_per_role_model_snapshot_and_complete_redacted_journal(tmp_path,monkeypatch):
    ct=phantom(tmp_path);cfg=config_file(tmp_path)
    prompt=tmp_path/'medial.txt';prompt.write_text('SPECIALIST ORIGINAL TASK',encoding='utf-8')
    role=tmp_path/'role.json';role.write_text(json.dumps(dict(api_key='fake-role-key',
        base_url='https://example.invalid/v1',model='specialist-vision')),encoding='utf-8')
    workflow=tmp_path/'workflow.json'
    workflow.write_text(json.dumps(dict(version=1,refinement_agents=[
        dict(id='boundary',kind='boundary'),
        dict(id='medial',kind='custom',prompt_file='medial.txt',model_profile='role.json',evidence='coordinator'),
        dict(id='coordinator',kind='coordinator')])),encoding='utf-8')
    def mutate():
        prompt.write_text('CHANGED TASK',encoding='utf-8')
        value=json.loads(role.read_text());value['model']='changed-model';role.write_text(json.dumps(value))
    calls=[];monkeypatch.setattr(vlm,'post_json',fake_transport(calls,on_identifier=mutate))
    output=tmp_path/'out'
    report=run(ct,output,allow_upload=True,config_file=cfg,workflow_file=workflow)
    assert len(calls)==5 and report['workflow']['expected_api_calls']==5
    assert calls[2]['model']=='specialist-vision' and calls[2]['key']=='fake-role-key'
    assert 'SPECIALIST ORIGINAL TASK' in calls[2]['prompt'] and 'CHANGED TASK' not in calls[2]['prompt']
    audit=json.loads((output/'refinement_audit.json').read_text(encoding='utf-8'))
    assert audit['agent_order']==['boundary','medial','coordinator'] and audit['api_calls']==3
    assert (output/'agent_refinement'/'medial'/'decision.json').exists()
    assert (output/'agent_refinement'/'medial'/'execution.json').exists()
    assert (output/'agent_refinement'/'medial'/'coverage.json').exists()
    journal=json.loads((output/'logs'/'run.json').read_text(encoding='utf-8'))
    assert journal['status']=='completed' and journal['api_call_count']==5
    api_calls=list((output/'logs'/'api_calls').iterdir())
    assert len(api_calls)==5 and all((path/'request.json').exists() and (path/'response.json').exists() for path in api_calls)
    for path in output.rglob('*'):
        if path.is_file() and path.suffix in ('.json','.jsonl','.txt','.html'):
            text=path.read_text(encoding='utf-8')
            assert 'fake-test-key' not in text and 'fake-role-key' not in text
    manifest=json.loads((output/'artifacts.json').read_text())
    for entry in manifest['files']:
        assert hashlib.sha256((output/entry['path']).read_bytes()).hexdigest()==entry['sha256']
    assert json.loads((output/'export_quality.json').read_text())['passed']


def test_invalid_final_json_keeps_raw_reply_and_flags_sides_instead_of_failing(tmp_path,monkeypatch):
    # An unusable reviewer answer must never cost the user the segmentation: the sides are
    # kept, flagged for checking, and the raw reply stays in the logs.
    calls=[];monkeypatch.setattr(vlm,'post_json',fake_transport(calls,invalid_review=True))
    output=tmp_path/'flagged'
    report=run(phantom(tmp_path),output,allow_upload=True,config_file=config_file(tmp_path))
    assert len(calls)==4
    records=[json.loads(p.read_text(encoding='utf-8')) for p in (output/'logs'/'api_calls').glob('*/response.json')]
    assert any('invalid-label' in record.get('raw_text','') for record in records)
    journal=json.loads((output/'logs'/'run.json').read_text(encoding='utf-8'))
    assert journal['status'] in ('completed','completed_with_warnings')
    assert (output/'maxillary_mask.nii.gz').exists()
    assert 'reviewer_answer_unusable' in json.dumps(report,default=str) or 'reviewer_answer_unusable' in ''.join(
        p.read_text(encoding='utf-8',errors='ignore') for p in output.rglob('*.json'))
    assert report['agent_review']['flagged_sides']


def test_in_memory_cli_configuration_does_not_read_or_write_a_key_config(tmp_path,monkeypatch):
    calls=[];monkeypatch.setattr(vlm,'post_json',fake_transport(calls))
    monkeypatch.setattr(config,'load_api_config',lambda *a:pytest.fail('Explicit in-memory config must not read local key file'))
    cfg=config.APIConfig('fake-memory-key','https://example.invalid/v1','memory-model')
    output=tmp_path/'out'
    report=run(phantom(tmp_path),output,allow_upload=True,api_config=cfg)
    assert len(calls)==4 and all(c['key']=='fake-memory-key' for c in calls)
    assert report['api']['model']=='memory-model'
    assert 'fake-memory-key' not in json.dumps(report)
    assert not list(output.rglob('*.local.json'))


def test_prepare_mode_has_quality_logs_and_manifest_without_api(tmp_path,monkeypatch):
    monkeypatch.setattr(vlm,'post_json',lambda *a:pytest.fail('No API for preparation'))
    output=tmp_path/'prepared'
    run(phantom(tmp_path),output,mode='prepare')
    assert (output/'input_quality.json').exists() and (output/'workflow.json').exists()
    assert (output/'artifacts.json').exists()
    state=json.loads((output/'logs'/'run.json').read_text(encoding='utf-8'))
    assert state['status']=='completed' and state['api_call_count']==0


def test_export_quality_failure_does_not_publish_final_artifacts(tmp_path,monkeypatch):
    from sinus_vlm import quality
    calls=[];monkeypatch.setattr(vlm,'post_json',fake_transport(calls))
    def invalid(*args):raise ValueError('synthetic export QC failure')
    monkeypatch.setattr(quality,'inspect_export',invalid)
    output=tmp_path/'failed_export'
    with pytest.raises(ValueError,match='export QC'):
        run(phantom(tmp_path),output,allow_upload=True,config_file=config_file(tmp_path))
    assert not (output/'maxillary_mask.nii.gz').exists() and not (output/'report.json').exists()
    assert (output/'_unapproved_export'/'maxillary_mask.nii.gz').exists()
    assert json.loads((output/'logs'/'run.json').read_text())['status']=='failed'


def _refusing(calls, refuse_prefix):
    from sinus_vlm.api_clients import APIRequestError
    inner = fake_transport(calls)
    def post(url, body, key, timeout):
        if refuse_prefix in body['messages'][0]['content'][0]['text']:
            calls.append(dict(prompt='refused', model=body['model'], key=key))
            raise APIRequestError(400, 'data_inspection_failed')
        return inner(url, body, key, timeout)
    return post


def test_provider_content_filter_on_review_keeps_and_flags_the_segmentation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(vlm, 'post_json', _refusing(calls, 'MAXILLARY MASK REVIEW AGENT'))
    output = tmp_path / 'refused_review'
    report = run(phantom(tmp_path), output, allow_upload=True, config_file=config_file(tmp_path))
    assert (output / 'maxillary_mask.nii.gz').exists()
    assert report['agent_review']['flagged_sides']
    assert any('content filter' in w for w in report['warnings'])


def test_provider_content_filter_on_every_request_still_gives_a_segmentation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(vlm, 'post_json', _refusing(calls, ''))     # every request refused
    output = tmp_path / 'refused_identifier'
    report = run(phantom(tmp_path), output, allow_upload=True, config_file=config_file(tmp_path))
    assert (output / 'maxillary_mask.nii.gz').exists()
    assert any('refused to read the identifier images' in w for w in report['warnings'])


def test_content_filter_is_not_a_terminal_http_error():
    from sinus_vlm.api_clients import APIRequestError
    from sinus_vlm.batch import _terminal_http
    assert _terminal_http(APIRequestError(400, 'data_inspection_failed')) is None
    assert _terminal_http(APIRequestError(401)) == 401
