"""Provider tests use dummy credentials and mock/local HTTP only."""
import json
from dataclasses import replace
import pytest
from sinus_vlm import vlm
from sinus_vlm.config import APIConfig,load_api_config,save_api_config,validate_api_config


def cfg(protocol='chat-completions',json_mode=True):
    provider={'chat-completions':'openai','anthropic-messages':'anthropic','gemini-generate-content':'google'}[protocol]
    return APIConfig('dummy-provider-key','https://example.invalid/v1','vision-model',json_mode,180,
                     provider,protocol)


def reply(protocol,text='{"selections":[{"side":"left","candidate_id":4}]}'):
    if protocol=='chat-completions':
        return dict(id='chat-id',model='returned-chat-model',usage={'total_tokens':12},
                    choices=[dict(message=dict(content=text),finish_reason='stop')])
    if protocol=='anthropic-messages':
        return dict(id='anthropic-id',model='returned-claude-model',usage={'output_tokens':9},
            content=[dict(type='thinking',thinking='private reasoning'),dict(type='text',text=text)],stop_reason='end_turn')
    return dict(responseId='gemini-id',modelVersion='returned-gemini-model',usageMetadata={'totalTokenCount':13},
        candidates=[dict(content=dict(parts=[dict(text='private reasoning',thought=True),dict(text=text)]),finishReason='STOP')])


@pytest.mark.parametrize('protocol',['chat-completions','anthropic-messages','gemini-generate-content'])
@pytest.mark.parametrize('json_mode',[True,False])
def test_provider_payload_and_metadata(monkeypatch,tmp_path,protocol,json_mode):
    captured={}
    def post(url,body,key,timeout,**kwargs):
        captured.update(url=url,body=body,key=key,headers=kwargs.get('extra_headers',{}))
        return reply(protocol)
    monkeypatch.setattr(vlm,'post_json',post)
    path=tmp_path/'candidate.png';path.write_bytes(b'fake-image-bytes')
    config=cfg(protocol,json_mode)
    selected,meta=vlm.select_with_vlm([dict(id=4)],[path],config)
    assert selected[0]['candidate_id']==4 and selected[0]['side']=='left'
    assert meta['provider']==config.provider and meta['protocol']==protocol
    assert meta['returned_model'] and meta['response_id'] and meta['usage']
    assert config.api_key not in captured['url']
    assert config.api_key not in json.dumps(captured['body'])
    assert config.api_key not in json.dumps(meta)
    if protocol=='chat-completions':
        assert captured['url'].endswith('/chat/completions') and captured['key']==config.api_key
        assert ('response_format' in captured['body'])==json_mode
        assert captured['body']['messages'][0]['content'][1]['image_url']['url'].startswith('data:image/png;base64,')
    elif protocol=='anthropic-messages':
        assert captured['url'].endswith('/messages') and captured['key'] is None
        assert captured['headers']['x-api-key']==config.api_key
        assert captured['headers']['anthropic-version']=='2026-10-21'
        assert captured['body']['max_tokens']>0
        assert captured['body']['messages'][0]['content'][0]['source']['media_type']=='image/png'
        assert ('output_config' in captured['body'])==json_mode
        if json_mode:
            schema=captured['body']['output_config']['format']['schema']
            assert schema['additionalProperties'] is False
            assert 'maximum' not in json.dumps(schema) and 'maxItems' not in json.dumps(schema)
    else:
        assert captured['url'].endswith('/models/vision-model:generateContent') and captured['key'] is None
        assert captured['headers']=={'x-goog-api-key':config.api_key}
        assert captured['body']['contents'][0]['parts'][1]['inlineData']['mimeType']=='image/png'
        assert captured['body']['generationConfig']['maxOutputTokens']>0
        assert ('responseMimeType' in captured['body']['generationConfig'])==json_mode


@pytest.mark.parametrize('protocol',['chat-completions','anthropic-messages','gemini-generate-content'])
def test_connection_check_routes_without_images(monkeypatch,protocol):
    captured={}
    def post(url,body,key,timeout,**kwargs):
        captured.update(url=url,body=body,kwargs=kwargs)
        return reply(protocol,'{"ok":true}')
    monkeypatch.setattr(vlm,'post_json',post)
    result=vlm.check_api_connection(cfg(protocol))
    assert result['protocol']==protocol
    assert 'inlineData' not in json.dumps(captured['body']) and 'image/png' not in json.dumps(captured['body'])
    assert 'dummy-provider-key' not in json.dumps(result)
    if protocol=='anthropic-messages':
        assert 'ok' in captured['body']['output_config']['format']['schema']['properties']
        assert 'selections' not in captured['body']['output_config']['format']['schema']['properties']


def test_config_defaults_preserve_old_positional_api(tmp_path):
    old=APIConfig('dummy-key','https://example.invalid/v1','old-model',False,90)
    assert old.provider=='custom' and old.api_format=='chat-completions'
    path=tmp_path/'old.json'
    path.write_text(json.dumps(dict(api_key='dummy-key',base_url=old.base_url,model=old.model)))
    assert load_api_config(path).provider=='custom'


@pytest.mark.parametrize('changed',[
    dict(base_url='https://different.invalid/v1'),dict(provider='anthropic'),dict(api_format='anthropic-messages')])
def test_no_cross_provider_or_endpoint_key_reuse(tmp_path,changed):
    path=tmp_path/'api.json'
    save_api_config(path,'original-dummy-key','https://example.invalid/v1','vision',provider='openai')
    settings=dict(base_url='https://example.invalid/v1',model='new-model',provider='openai')
    settings.update(changed)
    with pytest.raises(ValueError,match='API key'):
        save_api_config(path,'',**settings)
    assert load_api_config(path).api_key=='original-dummy-key'
    save_api_config(path,'new-dummy-key',**settings)
    assert load_api_config(path).api_key=='new-dummy-key'


def test_same_provider_blank_key_can_change_model(tmp_path):
    path=tmp_path/'api.json'
    save_api_config(path,'dummy-key','https://example.invalid/v1','old',provider='google',api_format='gemini-generate-content')
    save_api_config(path,'','https://EXAMPLE.invalid/v1/','new',provider='google',api_format='gemini-generate-content')
    config=load_api_config(path)
    assert config.model=='new' and config.api_key=='dummy-key'


@pytest.mark.parametrize('changes',[dict(provider=''),dict(api_format='ollama'),dict(api_key='key\nleak')])
def test_invalid_provider_config(changes):
    settings=dict(api_key='dummy',base_url='https://example.invalid/v1',model='vision')
    settings.update(changes)
    with pytest.raises(ValueError): validate_api_config(settings)


def test_gemini_model_path_is_escaped(monkeypatch):
    captured={}
    def post(url,*args,**kwargs):
        captured['url']=url
        return reply('gemini-generate-content','{"ok":true}')
    monkeypatch.setattr(vlm,'post_json',post)
    vlm.check_api_connection(replace(cfg('gemini-generate-content'),model='models/gemini-test'))
    assert '/models/gemini-test:generateContent' in captured['url']
    assert '/models/models/' not in captured['url']


@pytest.mark.parametrize('protocol',['anthropic-messages','gemini-generate-content'])
def test_no_text_response_rejected(monkeypatch,protocol):
    answer=reply(protocol)
    if protocol=='anthropic-messages': answer['content']=[dict(type='thinking',thinking='only thought')]
    else: answer['candidates'][0]['content']['parts']=[dict(text='only thought',thought=True)]
    monkeypatch.setattr(vlm,'post_json',lambda *args,**kwargs:answer)
    with pytest.raises(ValueError,match='no usable text'):
        vlm.check_api_connection(cfg(protocol))


def test_native_auth_headers_on_local_http_transport():
    from http.server import HTTPServer,BaseHTTPRequestHandler
    from threading import Thread
    captured=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            captured.append(dict(path=self.path,authorization=self.headers.get('Authorization'),
                google=self.headers.get('x-goog-api-key'),anthropic=self.headers.get('x-api-key'),
                version=self.headers.get('anthropic-version')))
            self.send_response(200);self.end_headers();self.wfile.write(b'{"ok":true}')
        def log_message(self,*args): pass
    server=HTTPServer(('127.0.0.1',0),Handler);thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        url=f'http://127.0.0.1:{server.server_port}/test'
        vlm.post_json(url,{},None,5,extra_headers={'x-goog-api-key':'fake-google'})
        vlm.post_json(url,{},None,5,extra_headers={'x-api-key':'fake-anthropic','anthropic-version':'2026-10-21'})
    finally:
        server.shutdown();server.server_close();thread.join()
    assert captured[0]['google']=='fake-google' and captured[0]['authorization'] is None
    assert captured[1]['anthropic']=='fake-anthropic' and captured[1]['authorization'] is None
    assert all('?' not in c['path'] for c in captured)
