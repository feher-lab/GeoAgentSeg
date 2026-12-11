"""Adapter/registry contracts; fake transports only, never actual credentials."""
import json
from dataclasses import replace
import pytest

from sinus_vlm import api_clients,vlm
from sinus_vlm.api_clients import ModelRequest,ModelResult,get_adapter
from sinus_vlm.config import APIConfig,API_FORMATS


def config(protocol='chat-completions'):
    return APIConfig('architecture-dummy-key','https://example.invalid/v1','vision-model',True,30,
                     'test-provider',protocol)


def wire_reply(protocol,text):
    if protocol=='chat-completions':
        return {'model':'returned','id':'response','usage':{'tokens':1},
                'choices':[{'message':{'content':text},'finish_reason':'stop'}]}
    if protocol=='anthropic-messages':
        return {'model':'returned','id':'response','usage':{'tokens':1},
                'content':[{'type':'text','text':text}],'stop_reason':'end_turn'}
    return {'modelVersion':'returned','responseId':'response','usageMetadata':{'tokens':1},
            'candidates':[{'content':{'parts':[{'text':text}]},'finishReason':'STOP'}]}


@pytest.mark.parametrize('protocol',API_FORMATS)
def test_each_registered_adapter_normalizes_one_call(protocol):
    calls=[]
    def transport(url,body,key,timeout,**kwargs):
        calls.append((url,body,key,timeout,kwargs))
        return wire_reply(protocol,'{"selections":[]}')
    request=ModelRequest('Return JSON.',('ZmFrZS1pbWFnZQ==',),vlm.SELECTION_SCHEMA)
    result=get_adapter(protocol).complete(config(protocol),request,transport)
    assert isinstance(result,ModelResult)
    assert result.text=='{"selections":[]}' and result.returned_model=='returned'
    assert result.response_id=='response' and result.usage=={'tokens':1}
    assert not result.truncated and len(calls)==1
    assert config(protocol).api_key not in repr(result)
    assert config(protocol).api_key not in calls[0][0]


def test_registry_and_unsupported_protocol_contract():
    assert set(api_clients.ADAPTER_REGISTRY)==set(API_FORMATS)
    for invalid in ('local-model','ollama',None,[]):
        with pytest.raises(ValueError,match='Unsupported commercial API format'):
            get_adapter(invalid)


def test_facade_resolves_monkeypatched_transport_at_call_time(monkeypatch):
    calls=[]
    for label in ('first','second'):
        def transport(url,body,key,timeout,label=label):
            calls.append(label)
            return wire_reply('chat-completions','{"selections":[]}')
        monkeypatch.setattr(vlm,'post_json',transport)
        selections,meta=vlm.select_with_vlm([],[],config())
        assert selections==[] and meta['provider']=='test-provider'
    assert calls==['first','second']


def test_facade_registry_seam_receives_model_neutral_request(monkeypatch,tmp_path):
    seen=[]
    original=json.dumps(vlm.SELECTION_SCHEMA,sort_keys=True)
    class SpyAdapter:
        api_format='contract-spy'
        def complete(self,config,request,transport):
            seen.append((request,transport))
            assert isinstance(request,ModelRequest) and request.images==('aW1hZ2U=',)
            # A future adapter cannot mutate the global task schema through this request.
            request.output_schema['adapter-local']='value'
            return ModelResult('{"selections":[]}',returned_model='spy-model')
    monkeypatch.setitem(api_clients.ADAPTER_REGISTRY,'contract-spy',SpyAdapter())
    transport=lambda *args,**kwargs:pytest.fail('Spy adapter must not call HTTP')
    monkeypatch.setattr(vlm,'post_json',transport)
    path=tmp_path/'candidate.png';path.write_bytes(b'image')
    selections,meta=vlm.select_with_vlm([], [path],replace(config(),api_format='contract-spy'))
    assert selections==[] and meta['returned_model']=='spy-model'
    assert seen[0][1] is transport
    assert json.dumps(vlm.SELECTION_SCHEMA,sort_keys=True)==original


def test_transport_and_error_compatibility_exports():
    assert vlm.APIRequestError is api_clients.APIRequestError
    assert vlm.post_json is api_clients.post_json
    error=vlm.APIRequestError(429,'insufficient_quota')
    assert error.status_code==429 and error.error_code=='insufficient_quota'
    assert 'HTTP 429' in str(error)


def test_json_object_model_receives_full_review_enum_contract(monkeypatch):
    from sinus_vlm.sinus_agents import REVIEW_SCHEMA,EXCLUDED
    captured={}
    def post(url,body,key,timeout):
        captured.update(body=body)
        return {'choices':[{'message':{'content':'{"verdicts":[],"limitations":"test"}'}}]}
    monkeypatch.setattr(vlm,'post_json',post)
    vlm._request_model(config(),'MAXILLARY MASK REVIEW AGENT\nCandidate table:\n[]',output_schema=REVIEW_SCHEMA)
    prompt=captured['body']['messages'][0]['content'][0]['text']
    schema=json.loads(prompt.split('Output JSON Schema:\n',1)[1].split('\nTask details:\n',1)[0])
    assert schema['properties']['verdicts']['items']['properties']['contamination']['items']['enum']==list(EXCLUDED)
    assert json.loads(prompt.split('Candidate table:\n',1)[1])==[]


def test_empty_truncated_connection_can_check_auth_but_not_select(monkeypatch):
    def transport(*args,**kwargs):
        return {'choices':[{'message':{'content':None},'finish_reason':'length'}],'id':'limited'}
    monkeypatch.setattr(vlm,'post_json',transport)
    assert vlm.check_api_connection(config())['response_id']=='limited'
    with pytest.raises(ValueError,match='no usable text'):
        vlm.select_with_vlm([],[],config())
