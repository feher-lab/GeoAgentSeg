import json
import pytest
from sinus_vlm.config import APIConfig,load_api_config
from sinus_vlm.pipeline import run
from sinus_vlm.vlm import select_with_vlm,parse_output
from test_pipeline import phantom


def config_file(tmp_path,**overrides):
    values=dict(api_key='fake-test-key',base_url='https://example.invalid/v1',model='any-vision-model')
    values.update(overrides)
    p=tmp_path/'api.json';p.write_text(json.dumps(values),encoding='utf-8')
    return p


def test_file_key_is_used_even_with_env_key(monkeypatch,tmp_path):
    monkeypatch.setenv('VLM_API_KEY','wrong-env-key')
    c=load_api_config(config_file(tmp_path))
    assert c.api_key=='fake-test-key' and c.api_key not in repr(c)


@pytest.mark.parametrize('overrides',[dict(api_key=''),dict(model=''),dict(base_url='http://example.invalid'),
    dict(base_url='https://example.invalid/v1?api_key=oops'),dict(json_mode='true'),dict(timeout=float('nan'))])
def test_invalid_config_rejected(tmp_path,overrides):
    with pytest.raises(ValueError): load_api_config(config_file(tmp_path,**overrides))


@pytest.mark.parametrize('json_mode',[True,False])
def test_api_request_and_secret_exclusion(monkeypatch,tmp_path,json_mode):
    from sinus_vlm import vlm
    captured={}
    def post(url,body,key,timeout):
        captured.update(url=url,body=body,key=key)
        return {'choices':[{'message':{'content':'{"selections":[{"side":"left","candidate_id":1}]}'}}],'id':'mock'}
    monkeypatch.setattr(vlm,'post_json',post)
    image=tmp_path/'test.png';image.write_bytes(b'fake-image')
    cfg=load_api_config(config_file(tmp_path,json_mode=json_mode))
    selected,meta=select_with_vlm([{'id':1}],[image],cfg)
    assert selected[0]['side']=='left'
    assert captured['key']==cfg.api_key
    assert captured['url']=='https://example.invalid/v1/chat/completions'
    assert ('response_format' in captured['body'])==json_mode
    assert cfg.api_key not in json.dumps(captured['body'])
    assert cfg.api_key not in json.dumps(meta)


def test_api_end_to_end_with_fake_response(monkeypatch,tmp_path):
    from sinus_vlm import vlm
    calls=[]
    def post(url,body,key,timeout):
        prompt=body['messages'][0]['content'][0]['text']
        calls.append(prompt)
        if prompt.startswith(('LOCAL MAXILLARY BOUNDARY AGENT', 'CONTINUOUS MAXILLARY SLICE COORDINATOR')):
            return {'choices':[{'message':{'content':json.dumps(dict(
                edits=[],assessment='No boundary edits required in this synthetic test.',limitations='Synthetic test response'))}}]}
        candidates=json.loads(prompt.split('Candidate table:\n')[1])
        selections=[dict(side='left' if c['center_voxel'][0]<32 else 'right',candidate_id=c['id']) for c in candidates]
        payload=dict(selections=selections)
        if 'MAXILLARY MASK REVIEW AGENT' in prompt:
            payload=dict(verdicts=[dict(side=item['side'],candidate_id=item['candidate_id'],
                structure='maxillary_air',decision='accept',purity='isolated',contamination=[],
                evidence=dict(axial='isolated maxillary air',coronal='isolated maxillary air',
                              sagittal='isolated maxillary air'),reason='Synthetic isolated cavity')
                for item in selections],limitations='Synthetic test response')
        return {'choices':[{'message':{'content':json.dumps(payload)}}]}
    monkeypatch.setattr(vlm,'post_json',post)
    p=phantom(tmp_path);out=tmp_path/'result';cfg=config_file(tmp_path)
    report=run(p,out,allow_upload=True,config_file=cfg)
    assert report['vlm_called'] and not report['missing_sides']
    assert report['agent_reviewed'] and report['maxillary_only'] and report['refinement_executed'] and len(calls)==4
    assert not report['refinement_applied']
    assert (out/'maxillary_mask.nii.gz').exists()
    assert (out/'model_3d.html').exists()
    assert 'fake-test-key' not in (out/'selection.json').read_text()
    assert 'fake-test-key' not in (out/'report.json').read_text()
    with pytest.raises(ValueError,match='not empty'): run(p,out,allow_upload=True,config_file=cfg)


def test_missing_key_fails_before_ct_access(tmp_path):
    with pytest.raises(ValueError,match='api_key'):
        run('missing.nii',tmp_path/'out',allow_upload=True,config_file=config_file(tmp_path,api_key=''))
    assert not (tmp_path/'out').exists()


def test_local_inference_mode_removed(tmp_path):
    with pytest.raises(ValueError,match='Invalid mode'):
        run('missing.nii',tmp_path/'out',mode='local')


def test_fenced_json():
    assert parse_output('```json\n{"selections":[]}\n```',[])[0]==[]


def test_real_http_transport_uses_bearer_header():
    from http.server import HTTPServer,BaseHTTPRequestHandler
    from threading import Thread
    from sinus_vlm.vlm import post_json
    captured={}
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            captured['auth']=self.headers['Authorization']
            captured['body']=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            self.send_response(200);self.end_headers();self.wfile.write(b'{"ok":true}')
        def log_message(self,*args): pass
    server=HTTPServer(('127.0.0.1',0),Handler)
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        assert post_json(f'http://127.0.0.1:{server.server_port}/test',{'model':'test'},'fake-key')['ok']
    finally:
        server.shutdown();server.server_close();thread.join()
    assert captured['auth']=='Bearer fake-key'
    assert 'fake-key' not in json.dumps(captured['body'])


def test_connection_check_does_not_send_ct_or_expose_key(monkeypatch,tmp_path):
    from sinus_vlm import vlm
    captured={}
    def post(url,body,key,timeout):
        captured.update(body)
        return {'model':'test-model','choices':[{'message':{'content':'{"ok":true}'}}],'id':'check'}
    monkeypatch.setattr(vlm,'post_json',post)
    c=load_api_config(config_file(tmp_path))
    result=vlm.check_api_connection(c)
    assert captured['max_completion_tokens']==64
    assert isinstance(captured['messages'][0]['content'],str)
    assert c.api_key not in json.dumps(result)
