"""Exercise the actual UI->saved profile->job->worker->pipeline->results path."""
from ui_helpers import pick_local_file,make_account,sign_in
import json
from pathlib import Path
from types import SimpleNamespace
from streamlit.testing.v1 import AppTest
from sinus_vlm import config,profiles,jobs,worker,vlm
from sinus_vlm.api_clients import APIRequestError
from test_pipeline import phantom
from test_workflow_integration import fake_transport


ROOT=Path(__file__).resolve().parents[1]


def widget(app,kind,label):
    return next(item for item in getattr(app,kind) if item.label==label)


def setup_page(tmp_path,monkeypatch,transport):
    from sinus_vlm import local_interface,physician_memory
    monkeypatch.setattr(local_interface,'SETTINGS_FILE',tmp_path/'interface.json')
    monkeypatch.setattr(physician_memory,'MEMORY_ROOT',tmp_path/'memory')
    monkeypatch.setattr(config,'DEFAULT_CONFIG',tmp_path/'legacy.json')
    monkeypatch.setattr(profiles,'DEFAULT_PROFILES_ROOT',tmp_path/'profiles')
    monkeypatch.setattr(jobs,'RESULTS_ROOT',tmp_path/'results')
    make_account(tmp_path,monkeypatch)
    def with_report(url,body,key,timeout):
        prompt=body['messages'][0]['content']
        prompt=prompt if isinstance(prompt,str) else prompt[0]['text']
        if prompt.startswith('CLINICAL REPORTING AGENT'):
            return dict(id='report',model=body['model'],choices=[dict(message=dict(content=
                'Findings. Both maxillary sinus air spaces were segmented and appear symmetric. '
                'Impression. Automatic segmentation complete; please review.'),finish_reason='stop')])
        return transport(url,body,key,timeout)
    monkeypatch.setattr(vlm,'post_json',with_report)
    def popen(args,**kwargs):
        worker.execute_job(args[-1])
        return SimpleNamespace(pid=987654)
    monkeypatch.setattr(jobs.subprocess,'Popen',popen)
    config.DEFAULT_CONFIG.write_text(json.dumps(dict(api_key='fake-ui-full-flow-key',
        base_url='https://example.invalid/v1',model='test-vision',provider='custom',
        api_format='chat-completions',json_mode=True,timeout=180)),encoding='utf-8')
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=45)
    sign_in(app)
    pick_local_file(app,'workspace_ct_path','Choose CT',phantom(tmp_path))
    widget(app,'number_input','Intensity offset (0 for HU data, -1000 for PhantomCT)').set_value(0.0).run(timeout=45)
    next(item for item in app.checkbox if item.label=='Allow sending images and text to the model').check().run(timeout=45)
    assert not app.exception and app.chat_input
    return app


def test_ui_reads_local_json_and_chat_starts_full_chain_and_shows_3d_and_clinical_summary(tmp_path,monkeypatch):
    calls=[];app=setup_page(tmp_path,monkeypatch,fake_transport(calls))
    app.chat_input[0].set_value('Segment both maxillary sinuses and check the boundaries carefully.').run(timeout=60)
    assert not app.exception and len(calls)==4
    row=jobs.list_jobs()[0]
    assert row['status']=='completed'
    result=Path(row['result_dir'])
    assert (result/'maxillary_mask.nii.gz').exists() and (result/'model_3d.html').exists()
    assert len(app.get('plotly_chart'))==1 and len(app.chat_input)==1
    assert not app.tabs and not app.text_area
    assert not any('API key' in item.label for item in app.text_input)
    assert 'check the boundaries' in json.loads((result/'report.json').read_text(encoding='utf-8'))['user_instruction']
    chat=[json.loads(l) for l in (Path(row['job_dir'])/'assistant'/'chat.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [e['kind'] for e in chat]==['text','report'] and chat[1]['content'].startswith('Findings.')
    assert not any('report' in b.label.lower() for b in app.get('download_button'))
    for path in list(result.rglob('*.json*'))+list((Path(row['job_dir'])/'assistant').rglob('*.json*')):
        assert 'fake-ui-full-flow-key' not in path.read_text(encoding='utf-8')


def test_ui_api_key_rejection_leaves_failed_record_and_actionable_message(tmp_path,monkeypatch):
    def reject(*args,**kwargs):raise APIRequestError(401,'invalid_api_key')
    app=setup_page(tmp_path,monkeypatch,reject)
    app.chat_input[0].set_value('start').run(timeout=60)
    assert not app.exception
    row=jobs.list_jobs()[0]
    assert row['status']=='failed' and row['http_status']==401
    assert any('API key' in md.value for m in app.chat_message for md in m.markdown)
    assert not (Path(row['job_dir'])/'result'/'maxillary_mask.nii.gz').exists()
    assert (Path(row['job_dir'])/'result'/'logs'/'run.json').exists()


