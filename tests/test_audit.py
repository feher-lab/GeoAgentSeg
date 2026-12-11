"""Local journals are complete, isolated and credential-safe; no paid API calls."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
import json

import numpy as np
from PIL import Image
import pytest

from sinus_vlm.audit import RunAudit, get_audit, record_event, sanitize
from sinus_vlm.config import APIConfig
from sinus_vlm import vlm


def test_atomic_log_replace_retries_only_transient_windows_locks(tmp_path,monkeypatch):
    from sinus_vlm import audit
    target=tmp_path/'run.json';target.write_text('{"old":true}',encoding='utf-8')
    original=Path.replace;attempts=[];delays=[]
    def replace(path,destination):
        attempts.append(1)
        if len(attempts)<3:
            assert json.loads(target.read_text(encoding='utf-8'))=={'old':True}
            error=PermissionError('synthetic sharing lock');error.winerror=32
            raise error
        return original(path,destination)
    monkeypatch.setattr(Path,'replace',replace)
    monkeypatch.setattr(audit,'sleep',delays.append)
    audit._atomic_json(target,{'new':True})
    assert len(attempts)==3 and delays==[.025,.05]
    assert json.loads(target.read_text(encoding='utf-8'))=={'new':True}
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('winerror,expected_attempts',[(5,5),(None,1)])
def test_persistent_log_error_still_propagates_preserving_previous_json(tmp_path,monkeypatch,winerror,expected_attempts):
    from sinus_vlm import audit
    target=tmp_path/'run.json';target.write_text('{"old":true}',encoding='utf-8')
    attempts=[]
    def replace(*args):
        attempts.append(1)
        error=PermissionError('synthetic permanent permission error')
        if winerror is not None:error.winerror=winerror
        raise error
    monkeypatch.setattr(Path,'replace',replace)
    monkeypatch.setattr(audit,'sleep',lambda seconds:None)
    with pytest.raises(PermissionError):audit._atomic_json(target,{'new':True})
    assert len(attempts)==expected_attempts
    assert json.loads(target.read_text(encoding='utf-8'))=={'old':True}
    assert not list(tmp_path.glob('*.tmp'))


def config(protocol='chat-completions'):
    return APIConfig('synthetic-test-secret', 'https://example.invalid/v1', 'test-vision-model',
                     api_format=protocol)


def test_logged_connection_check_also_preserves_redacted_api_records(tmp_path,monkeypatch):
    def post(*args,**kwargs):
        return dict(id='connection-test',model='test-vision-model',choices=[dict(message=dict(content='{"ok":true}'))])
    monkeypatch.setattr(vlm,'post_json',post)
    result=vlm.check_api_connection(config(),output=tmp_path/'check')
    assert result['response_id']=='connection-test'
    state=json.loads((tmp_path/'check'/'logs'/'run.json').read_text())
    assert state['status']=='completed' and state['api_call_count']==1
    assert (tmp_path/'check'/'artifacts.json').exists()
    assert 'synthetic-test-secret' not in (tmp_path/'check'/'logs'/'events.json').read_text()


def records(audit):
    return json.loads((audit.directory / 'events.json').read_text(encoding='utf-8'))


def call_dir(audit):
    return next((audit.directory / 'api_calls').iterdir())


def all_text(audit):
    return '\n'.join(path.read_text(encoding='utf-8') for path in audit.directory.rglob('*.json*'))


def test_run_stage_and_strict_json(tmp_path):
    audit = RunAudit(tmp_path, run_metadata={'ct': Path('example.nii')})
    with audit.activate():
        assert get_audit() is audit
        with audit.stage('prepare', value=np.int64(7)):
            record_event('statistics', array=np.zeros((2, 3)), bad=float('nan'))
    assert get_audit() is None
    audit.finish('completed', result=Path('mask.nii.gz'))
    events = records(audit)
    assert [item['event'] for item in events] == [
        'run_started', 'stage_started', 'statistics', 'stage_completed', 'run_finished']
    assert events[2]['data']['array']['shape'] == [2, 3]
    assert events[2]['data']['bad'] is None
    assert events[1]['data']['value'] == 7
    lines = (audit.directory / 'events.jsonl').read_text(encoding='utf-8').splitlines()
    assert [json.loads(line) for line in lines] == events
    summary = json.loads((audit.directory / 'run.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'completed' and summary['event_count'] == len(events)


def test_secret_fields_and_known_secret_values_filtered_recursively(tmp_path):
    audit = RunAudit(tmp_path, secrets=('do-not-log-this',))
    audit.add_secret('another-private-key')
    audit.event('nested', value={'api_key': 'unknown-secret', 'headers': {'Authorization': 'anything'},
        'content': ['prefix do-not-log-this suffix', 'another-private-key'],
        'inlineData': {'data': 'A' * 100}, 'image_url': {'url': 'data:image/png;base64,YWJjZA=='}})
    text = all_text(audit)
    for forbidden in ('do-not-log-this', 'another-private-key', 'unknown-secret', 'anything', 'YWJjZA==', 'A' * 100):
        assert forbidden not in text
    assert '[REDACTED]' in text and '[IMAGE DATA OMITTED]' in text


def test_invalid_json_raw_credentials_and_base64_filtered():
    text = sanitize('broken {"api_key":"unknown-key", "Authorization":"secret" data:image/png;base64,YWJjZA==')
    assert 'unknown-key' not in text and '"secret"' not in text and 'YWJjZA==' not in text
    assert 'A' * 600 not in sanitize('prefix ' + 'A' * 600 + ' end')


def test_stage_exception_preserves_redacted_traceback(tmp_path):
    audit = RunAudit(tmp_path, secrets=('hidden-private-key',))
    with pytest.raises(ValueError):
        with audit.stage('api'):
            raise ValueError('provider echoed hidden-private-key')
    error = records(audit)[-1]['data']['error']
    assert error['type'] == 'ValueError' and 'Traceback' in error['traceback']
    assert 'hidden-private-key' not in all_text(audit)


def test_nested_contexts_and_threads_are_isolated(tmp_path):
    first, second = RunAudit(tmp_path / 'first'), RunAudit(tmp_path / 'second')
    def work(audit, name):
        with audit.activate():
            for i in range(5):
                record_event(name, i=i)
        return get_audit()
    with first.activate():
        with second.activate():
            assert get_audit() is second
        assert get_audit() is first
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(lambda pair: work(*pair), [(first, 'only_first'), (second, 'only_second')])) == [None, None]
    assert all(e['event'] != 'only_second' for e in records(first))
    assert all(e['event'] != 'only_first' for e in records(second))


def test_context_copy_parallel_events_keep_sequences_unique(tmp_path):
    audit = RunAudit(tmp_path)
    with audit.activate():
        contexts = [copy_context() for _ in range(20)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda context: context.run(record_event, 'parallel'), contexts))
    assert [e['sequence'] for e in records(audit)] == list(range(1, 22))


def test_reused_directory_cannot_overwrite_audit(tmp_path):
    audit = RunAudit(tmp_path)
    original = (audit.directory / 'run.json').read_bytes()
    with pytest.raises(ValueError, match='not empty'):
        RunAudit(tmp_path)
    assert (audit.directory / 'run.json').read_bytes() == original


def test_logging_error_is_visible(monkeypatch, tmp_path):
    audit = RunAudit(tmp_path)
    def fail(*args):
        raise OSError('disk is full')
    monkeypatch.setattr(audit, '_write', fail)
    with pytest.raises(OSError, match='disk is full'):
        audit.event('required_event')


def test_cycle_array_and_dataclass_sanitize():
    @dataclass
    class Data:
        api_key: str
        path: Path
    cycle = []
    cycle.append(cycle)
    value = sanitize({'cycle': cycle, 'data': Data('never', Path('example')), 'blob': b'binary'})
    assert value['cycle'][0] == '[CIRCULAR VALUE]'
    assert value['data']['api_key'] == '[REDACTED]'
    assert value['blob']['omitted']
    json.dumps(value, allow_nan=False)


@pytest.mark.parametrize('protocol', ['chat-completions', 'anthropic-messages', 'gemini-generate-content'])
def test_facade_logs_neutral_request_images_and_provider_response(monkeypatch, tmp_path, protocol):
    image = tmp_path / 'image.png'
    Image.new('RGB', (17, 23)).save(image)
    observed = []
    def transport(*args, **kwargs):
        observed.append((args, kwargs))
        text = '{"ok":true,"note":"synthetic-test-secret"}'
        if protocol == 'anthropic-messages':
            return dict(content=[dict(type='text', text=text)], model='returned', id='test-id', usage=dict(input_tokens=2))
        if protocol == 'gemini-generate-content':
            return dict(candidates=[dict(content=dict(parts=[dict(text=text)]))], modelVersion='returned', responseId='test-id')
        return dict(choices=[dict(message=dict(content=text))], model='returned', id='test-id')
    monkeypatch.setattr(vlm, 'post_json', transport)
    audit = RunAudit(tmp_path / 'run')
    with audit.activate():
        raw, metadata = vlm._request_model(config(protocol), 'TEST AGENT\nPlease inspect.', [image])
    request = json.loads((call_dir(audit) / 'request.json').read_text(encoding='utf-8'))
    response = json.loads((call_dir(audit) / 'response.json').read_text(encoding='utf-8'))
    assert request['images'][0]['width'] == 17 and request['images'][0]['height'] == 23
    assert len(request['images'][0]['sha256']) == 64
    assert request['output_schema']['type'] == 'object'
    assert 'Output JSON Schema:' in request['prompt']
    assert 'provider_response' in response and response['status'] == 'completed'
    assert response['normalized_metadata']['response_id'] == 'test-id'
    assert response['raw_text'] == '{"ok":true,"note":"[REDACTED]"}'
    assert 'synthetic-test-secret' not in all_text(audit)
    assert len(observed) == 1
    assert 'synthetic-test-secret' in raw  # Return value behavior is preserved.


def test_adapter_failure_retains_response_and_error(monkeypatch, tmp_path):
    monkeypatch.setattr(vlm, 'post_json', lambda *args: {'error': {'message': 'synthetic-test-secret'}})
    audit = RunAudit(tmp_path)
    with audit.activate(), pytest.raises(ValueError, match='no completion choices'):
        vlm._request_model(config(), 'TEST\nMalformed response')
    assert (call_dir(audit) / 'response.json').exists() and (call_dir(audit) / 'error.json').exists()
    assert 'provider_response' in json.loads((call_dir(audit) / 'response.json').read_text())
    assert 'synthetic-test-secret' not in all_text(audit)


def test_invalid_model_json_text_is_retained(monkeypatch, tmp_path):
    monkeypatch.setattr(vlm, 'post_json', lambda *args: {'choices': [{'message': {'content': 'not valid JSON'}}]})
    audit = RunAudit(tmp_path)
    with audit.activate(), pytest.raises(ValueError):
        vlm.select_with_vlm([], [], config())
    response = json.loads((call_dir(audit) / 'response.json').read_text())
    assert response['raw_text'] == 'not valid JSON'
    assert records(audit)[-1]['event'] == 'model_output_validation_failed'


@pytest.mark.parametrize('status,body', [(200, b'{this is invalid JSON synthetic-test-secret'),
                                       (401, b'{"error":{"code":"invalid_api_key","message":"synthetic-test-secret"}}')])
def test_http_malformed_or_failure_body_retained_without_key(tmp_path, status, body):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    audit = RunAudit(tmp_path)
    cfg = APIConfig('synthetic-test-secret', f'http://127.0.0.1:{server.server_port}', 'test')
    try:
        with audit.activate(), pytest.raises((ValueError, RuntimeError)):
            vlm._request_model(cfg, 'TEST\nInvalid server response')
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    response = json.loads((call_dir(audit) / 'response.json').read_text())
    assert response['http_status'] == status and 'raw_http_text' in response
    assert (call_dir(audit) / 'error.json').exists()
    assert 'synthetic-test-secret' not in all_text(audit)
