from types import SimpleNamespace
"""Any vision model: local/keyless endpoints, prose-wrapped JSON, small image budgets."""
import json

import pytest
from PIL import Image

from sinus_vlm import config, local_interface, vlm
from sinus_vlm.model_io import extract_json_text, fit_images


def base(**kw):
    value = dict(provider='ollama', api_format='chat-completions', base_url='http://127.0.0.1:11434/v1',
                 model='any-vision-model', json_mode=False, timeout=300)
    value.update(kw)
    return value


@pytest.mark.parametrize('url', ['http://127.0.0.1:11434/v1', 'http://localhost:8000/v1',
                                 'http://192.168.1.20:1234/v1', 'http://gpu-box.local/v1'])
def test_local_or_lan_models_need_no_key_and_may_use_http(url):
    cfg = config.validate_api_config(base(base_url=url))
    assert cfg.api_key == '' and cfg.base_url == url


@pytest.mark.parametrize('value', [base(base_url='http://api.example.com/v1', api_key='k'),
                                   base(base_url='https://api.example.com/v1'),
                                   base(max_images=0), base(max_image_side=10)])
def test_public_plain_http_keyless_public_or_bad_limits_are_rejected(value):
    with pytest.raises(ValueError):
        config.validate_api_config(value)


def test_interface_json_accepts_keyless_local_model_and_limits(tmp_path):
    path = tmp_path / 'local.json'
    path.write_text(json.dumps(base(max_images=4, max_image_side=1568)), encoding='utf-8')
    info = local_interface.api_file_status(path, strict=True, check_key=True)
    assert info['ready'] and info['model'] == 'any-vision-model'
    path.write_text(json.dumps(base(base_url='https://api.example.com/v1')), encoding='utf-8')
    assert not local_interface.api_file_status(path, strict=True)['ready']


@pytest.mark.parametrize('text', [
    '{"a": 1}',
    '<think>reasoning {not json}</think>\n{"a": 1}',
    'reasoning only</think>{"a": 1}',
    '```json\n{"a": 1}\n```',
    'Here is my answer: {"a": 1} Hope this helps {x}',
    'prefix {"note": "brace } in string", "a": 1} suffix'])
def test_json_is_recovered_from_any_reply_style(text):
    assert json.loads(extract_json_text(text))['a'] == 1


def test_image_budget_tiles_and_downscales(tmp_path):
    paths = []
    for index in range(7):
        path = tmp_path / f'p{index}.png'
        Image.new('RGB', (900, 400), (index * 30, 0, 0)).save(path)
        paths.append(path)
    assert fit_images(paths) == paths
    tiled = fit_images(paths, max_images=3, max_side=1000, out_dir=tmp_path / 'out')
    assert len(tiled) == 3 and all(max(Image.open(p).size) <= 1000 for p in tiled)
    small = fit_images(paths[:2], max_side=512, out_dir=tmp_path / 'small')
    assert len(small) == 2 and all(max(Image.open(p).size) <= 512 for p in small)


def test_selection_with_a_keyless_model_without_json_mode_and_one_image_limit(tmp_path, monkeypatch):
    captured = {}
    def post(url, body, key, timeout, **kwargs):
        captured.update(url=url, body=body, key=key)
        text = ('<think>compare candidates</think>Sure! {"selections":[{"side":"left","candidate_id":1,'
                '"confidence":0.9},{"side":"right","candidate_id":2,"confidence":0.8}],"limitations":"x"}')
        return dict(id='local', model='any-vision-model', choices=[dict(message=dict(content=text), finish_reason='stop')])
    monkeypatch.setattr(vlm, 'post_json', post)
    images = []
    for index in range(3):
        path = tmp_path / f'c{index}.png'
        Image.new('RGB', (320, 300)).save(path)
        images.append(path)
    cfg = config.validate_api_config(base(max_images=1))
    selected, meta = vlm.select_with_vlm([dict(id=1), dict(id=2)], images, cfg)
    assert [s['candidate_id'] for s in selected] == [1, 2]
    assert captured['url'] == 'http://127.0.0.1:11434/v1/chat/completions' and not captured['key']
    assert 'response_format' not in captured['body']
    content = captured['body']['messages'][0]['content']
    assert sum(1 for part in content if part['type'] == 'image_url') == 1


def test_every_example_config_has_the_interface_format():
    from pathlib import Path
    folder = Path(__file__).resolve().parents[1] / 'models' / 'templates'
    files = sorted(folder.glob('*.json'))
    assert len(files) >= 10
    for path in files:
        data = json.loads(path.read_text(encoding='utf-8'))
        local_interface.validate_interface_shape(data)
        config.validate_api_config(data, base_dir=path.parent, load_key=False)


def test_extra_body_reaches_the_request_and_cannot_override_core_fields():
    from sinus_vlm import config, api_clients
    base = dict(base_url='https://api.deepseek.com', model='deepseek-flash', api_key='sk-x', json_mode=False)
    cfg = config.validate_api_config(dict(base, extra_body={'thinking': {'type': 'disabled'}}))
    sent = {}
    def transport(url, body, key, timeout):
        sent.update(body); return dict(choices=[dict(message=dict(content='{}'), finish_reason='stop')])
    request = SimpleNamespace(prompt='p', images=[], schema=None, check=False)
    try:
        api_clients.get_adapter('chat-completions').complete(cfg, request, transport)
    except Exception:
        pass
    assert sent.get('thinking') == {'type': 'disabled'} and sent['model'] == 'deepseek-flash'
    with pytest.raises(ValueError, match='cannot set'):
        config.validate_api_config(dict(base, extra_body={'model': 'other'}))
    with pytest.raises(ValueError, match='JSON object'):
        config.validate_api_config(dict(base, extra_body=['x']))
