"""One key per text file: code reads it at run time; profiles store only the path."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from sinus_vlm import cli, config, jobs, profiles, vlm, worker
from sinus_vlm.pipeline import run
from test_pipeline import phantom
from test_workflow_integration import fake_transport

ROOT = Path(__file__).resolve().parents[1]


def key_file(tmp_path, name, content):
    path = tmp_path / 'keys' / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(content, encoding='utf-8')
    return path


def test_config_reads_key_file_relative_to_config_and_never_echoes_content(tmp_path):
    key_file(tmp_path, 'openai.txt', '﻿fake-file-key-123\n\n')
    cfg = tmp_path / 'api.json'
    cfg.write_text(json.dumps(dict(api_key_file='keys/openai.txt', base_url='https://example.invalid/v1', model='m')))
    loaded = config.load_api_config(cfg)
    assert loaded.api_key == 'fake-file-key-123' and loaded.api_key_file == str(tmp_path / 'keys' / 'openai.txt')
    assert 'fake-file-key-123' not in repr(loaded)
    for content, match in (('line-one\nline-two\n', '只包含一行'), ('{"api_key":"x"}', '不要写 JSON'), ('', '找不到|空')):
        bad = key_file(tmp_path, 'bad.txt', content)
        if not content:
            bad.unlink()
        cfg.write_text(json.dumps(dict(api_key_file=str(bad), base_url='https://example.invalid/v1', model='m')))
        with pytest.raises(ValueError, match=match) as caught:
            config.load_api_config(cfg)
        assert 'line-one' not in str(caught.value) and 'line-two' not in str(caught.value)
    with pytest.raises(ValueError, match='二选一'):
        config.validate_api_config(dict(api_key='x', api_key_file=str(tmp_path / 'keys' / 'openai.txt'),
                                        base_url='https://example.invalid/v1', model='m'))
    assert config.key_file_status(tmp_path / 'nope.txt') == 'missing'


def test_profile_stores_path_only_and_listing_never_reads_the_file(tmp_path, monkeypatch):
    path = key_file(tmp_path, 'anthropic.txt', 'fake-claude-file-key\n')
    meta = profiles.save_profile('Claude 文件', 'anthropic', '', 'https://api.anthropic.com/v1', 'claude-x',
                                 root=tmp_path / 'profiles', api_key_file=str(path))
    stored = (tmp_path / 'profiles' / f"{meta['id']}.json").read_text(encoding='utf-8')
    assert 'fake-claude-file-key' not in stored and json.loads(stored)['api_key_file'] == str(path)
    assert 'api_key' not in json.loads(stored)
    monkeypatch.setattr(config, 'read_key_file', lambda *a: pytest.fail('listing must not read key files'))
    listed = profiles.list_profiles(tmp_path / 'profiles')[0]
    assert listed['key_source'] == 'file' and listed['key_present']
    monkeypatch.undo()
    assert profiles.load_profile(meta['id'], tmp_path / 'profiles').api_key == 'fake-claude-file-key'
    path.unlink()
    listed = profiles.list_profiles(tmp_path / 'profiles')[0]   # still listed, flagged
    assert not listed['key_present']
    with pytest.raises(ValueError, match='找不到 key 文件'):
        profiles.load_profile(meta['id'], tmp_path / 'profiles')
    with pytest.raises(ValueError, match='不要再直接填写'):
        profiles.save_profile('x', 'openai', 'typed', 'https://api.openai.com/v1', 'm',
                              root=tmp_path / 'profiles', api_key_file=str(tmp_path / 'x.txt'))


def test_pipeline_uses_the_file_key_and_outputs_never_contain_it(tmp_path, monkeypatch):
    path = key_file(tmp_path, 'openai.txt', 'fake-run-file-key')
    cfg = tmp_path / 'api.json'
    cfg.write_text(json.dumps(dict(api_key_file=str(path), base_url='https://example.invalid/v1', model='m')))
    calls = []
    monkeypatch.setattr(vlm, 'post_json', fake_transport(calls))
    run(phantom(tmp_path), tmp_path / 'out', allow_upload=True, config_file=cfg)
    assert calls and all(c['key'] == 'fake-run-file-key' for c in calls)
    for item in (tmp_path / 'out').rglob('*'):
        if item.is_file() and item.suffix in ('.json', '.jsonl', '.txt', '.html'):
            assert 'fake-run-file-key' not in item.read_text(encoding='utf-8')


def test_changing_the_key_file_after_submission_stops_before_api(tmp_path, monkeypatch):
    path = key_file(tmp_path, 'openai.txt', 'fake-first-key')
    cfg = tmp_path / 'api.json'
    cfg.write_text(json.dumps(dict(api_key_file=str(path), base_url='https://example.invalid/v1', model='m')))
    monkeypatch.setattr(jobs, 'RESULTS_ROOT', tmp_path / 'results')
    monkeypatch.setattr(jobs.subprocess, 'Popen', lambda args, **kw: SimpleNamespace(pid=4242))
    directory = jobs.launch_job(jobs.JobRequest(str(phantom(tmp_path)), config_file=str(cfg), allow_upload=True))
    path.write_text('fake-second-key', encoding='utf-8')
    monkeypatch.setattr('sinus_vlm.pipeline.run', lambda *a, **k: pytest.fail('must not run'))
    state = worker.execute_job(directory)
    assert state['status'] == 'failed' and '已改变' in state['message']
    assert 'fake-second-key' not in json.dumps(state, ensure_ascii=False)


def test_cli_profile_with_key_file_and_model_override(tmp_path, monkeypatch):
    path = key_file(tmp_path, 'openai.txt', 'fake-cli-file-key')
    monkeypatch.setattr(profiles, 'DEFAULT_PROFILES_ROOT', tmp_path / 'profiles')
    profiles.save_profile('文件配置', 'openai', '', 'https://api.openai.com/v1', 'gpt-a', api_key_file=str(path))
    args = cli.build_parser([]).parse_args(['--profile', '文件配置', '--model', 'gpt-b'])
    cfg = cli.resolve_api_config(args)
    assert cfg.api_key == 'fake-cli-file-key' and cfg.model == 'gpt-b'


