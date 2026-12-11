"""Profile tests use fake credentials and temporary folders only."""
import json
from pathlib import Path
from uuid import uuid4

import pytest

from sinus_vlm import profiles
from sinus_vlm.providers import PROVIDERS


def _save(root, **kwargs):
    values = dict(name='视觉测试', provider='openai', api_key='fake-openai-key',
                  base_url='https://api.openai.com/v1', model='vision-test', root=root)
    values.update(kwargs)
    return profiles.save_profile(**values)


def test_separate_keys_and_secret_free_metadata(tmp_path):
    first = _save(tmp_path)
    second = _save(tmp_path, name='Claude 测试', provider='anthropic', api_key='fake-claude-key',
                   base_url='https://api.anthropic.com/v1', model='claude-test')
    assert profiles.load_profile(first['id'], tmp_path).api_key == 'fake-openai-key'
    assert profiles.load_profile(second['id'], tmp_path).api_key == 'fake-claude-key'
    public = profiles.list_profiles(tmp_path)
    assert len(public) == 2
    assert 'fake-openai-key' not in repr(public)
    assert 'fake-claude-key' not in repr(public)
    assert all('api_key' not in item and item['key_present'] for item in public)
    assert first == profiles.public_profile(first['id'], tmp_path)


def test_blank_key_preserves_only_same_target(tmp_path):
    first = _save(tmp_path)
    _save(tmp_path, profile_id=first['id'], api_key='', model='another-model', base_url='https://API.OPENAI.COM/v1/')
    assert profiles.load_profile(first['id'], tmp_path).api_key == 'fake-openai-key'
    for changes in (
        dict(provider='custom'),
        dict(base_url='https://different.example/v1'),
        dict(api_format='anthropic-messages'),
    ):
        with pytest.raises(ValueError, match='新 API key'):
            _save(tmp_path, profile_id=first['id'], api_key='', **changes)
    assert profiles.load_profile(first['id'], tmp_path).model == 'another-model'


def test_can_change_target_with_explicit_new_key(tmp_path):
    first = _save(tmp_path)
    changed = _save(tmp_path, profile_id=first['id'], provider='google', api_key='fake-google-key',
                    base_url='https://generativelanguage.googleapis.com/v1beta', model='gemini-test')
    assert changed['provider'] == 'google'
    assert changed['api_format'] == 'gemini-generate-content'
    assert profiles.load_profile(first['id'], tmp_path).api_key == 'fake-google-key'
    assert profiles.load_profile(first['id'], tmp_path).provider == 'google'
    assert profiles.load_profile(first['id'], tmp_path).api_format == 'gemini-generate-content'


def test_new_profile_never_borrows_another_key(tmp_path):
    _save(tmp_path)
    with pytest.raises(ValueError, match='api_key'):
        _save(tmp_path, api_key='')
    assert len(profiles.list_profiles(tmp_path)) == 1


def test_duplicate_names_do_not_overwrite_models(tmp_path):
    first = _save(tmp_path)
    second = _save(tmp_path, model='second-model')
    assert first['id'] != second['id']
    assert len(profiles.list_profiles(tmp_path)) == 2


def test_display_name_is_not_a_filename(tmp_path):
    result = _save(tmp_path, name='../外部/名称')
    assert Path(result['config_path']).parent == tmp_path
    assert Path(result['config_path']).stem == result['id']
    assert len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize('profile_id', ['../api.local', '..\\api.local', 'not-a-uuid', '', '/tmp/config', 123])
def test_rejects_path_traversal_and_invalid_ids(tmp_path, profile_id):
    with pytest.raises(ValueError, match='ID'):
        profiles.load_profile(profile_id, tmp_path)
    with pytest.raises(ValueError, match='ID'):
        _save(tmp_path, profile_id=profile_id)


def test_failures_leave_old_profile_and_no_temporary_files(tmp_path, monkeypatch):
    original = _save(tmp_path)
    original_bytes = Path(original['config_path']).read_bytes()
    with pytest.raises(ValueError):
        _save(tmp_path, profile_id=original['id'], timeout=-1)
    assert Path(original['config_path']).read_bytes() == original_bytes
    def fail_replace(*args):
        raise OSError('simulated disk failure')
    monkeypatch.setattr(profiles.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='disk failure'):
        _save(tmp_path, profile_id=original['id'], name='renamed')
    assert Path(original['config_path']).read_bytes() == original_bytes
    assert len(list(tmp_path.iterdir())) == 1


def test_bad_or_unrelated_files_do_not_hide_good_profiles(tmp_path):
    good = _save(tmp_path)
    (tmp_path / 'api.local.json').write_text('{"api_key":"unrelated-fake"}', encoding='utf-8')
    (tmp_path / f'{uuid4()}.json').write_text('{broken', encoding='utf-8')
    assert profiles.list_profiles(tmp_path) == [good]


def test_corrupt_existing_config_fails_safely_without_overwrite(tmp_path):
    good = _save(tmp_path)
    path = Path(good['config_path'])
    record = json.loads(path.read_text(encoding='utf-8'))
    record['base_url'] = None
    path.write_text(json.dumps(record), encoding='utf-8')
    before = path.read_bytes()
    with pytest.raises(ValueError):
        _save(tmp_path, profile_id=good['id'], api_key='')
    assert path.read_bytes() == before


def test_profile_symlink_cannot_escape_root(tmp_path):
    folder = tmp_path / 'profiles'
    folder.mkdir()
    outside = tmp_path / 'outside.json'
    outside.write_text('{"api_key":"fake-external-key"}', encoding='utf-8')
    profile_id = str(uuid4())
    path = folder / f'{profile_id}.json'
    try:
        path.symlink_to(outside)
    except OSError:
        pytest.skip('Symlink creation is unavailable on this Windows account.')
    with pytest.raises(ValueError, match='超出'):
        profiles.load_profile(profile_id, folder)
    assert profiles.list_profiles(folder) == []


def test_migrates_valid_legacy_once_without_modifying_source(tmp_path):
    source = tmp_path / 'old.json'
    value = dict(api_key='fake-legacy-key', base_url='https://api.openai.com/v1/', model='legacy-vision')
    source.write_text(json.dumps(value), encoding='utf-8')
    before = source.read_bytes()
    folder = tmp_path / 'profiles'
    first = profiles.migrate_legacy(source, folder)
    second = profiles.migrate_legacy(source, folder)
    assert first == second
    assert first['provider'] == 'openai'
    assert profiles.load_profile(first['id'], folder).api_key == 'fake-legacy-key'
    assert source.read_bytes() == before
    assert len(profiles.list_profiles(folder)) == 1
    assert 'fake-legacy-key' not in repr(first)
    # Editing the imported profile must not cause the legacy source to reimport.
    profiles.save_profile('重命名', 'openai', '', first['base_url'], 'new-model',
                          profile_id=first['id'], root=folder)
    assert profiles.migrate_legacy(source, folder)['name'] == '重命名'
    assert len(profiles.list_profiles(folder)) == 1


@pytest.mark.parametrize('content', ['', '{}', '{invalid', '[]', '{"api_key": ""}'])
def test_missing_or_invalid_legacy_is_ignored(tmp_path, content):
    source = tmp_path / 'old.json'
    assert profiles.migrate_legacy(source, tmp_path / 'profiles') is None
    source.write_text(content, encoding='utf-8')
    assert profiles.migrate_legacy(source, tmp_path / 'profiles') is None
    assert not (tmp_path / 'profiles').exists()


def test_defaults_are_resolved_at_call_time(tmp_path, monkeypatch):
    source = tmp_path / 'legacy.json'
    source.write_text(json.dumps(dict(api_key='fake-key', base_url='https://api.deepseek.com',
                                      model='deepseek-flash')), encoding='utf-8')
    monkeypatch.setattr(profiles.config, 'DEFAULT_CONFIG', source)
    monkeypatch.setattr(profiles, 'DEFAULT_PROFILES_ROOT', tmp_path / 'profiles')
    imported = profiles.migrate_legacy()
    assert imported['provider'] == 'deepseek'
    assert profiles.list_profiles() == [imported]


def test_catalog_covers_protocols_and_custom_model_ids(tmp_path):
    assert set(PROVIDERS) == {'openai', 'anthropic', 'google', 'qwen', 'zhipu', 'deepseek', 'custom'}
    assert {x['api_format'] for x in PROVIDERS.values()} == {
        'chat-completions', 'anthropic-messages', 'gemini-generate-content'}
    result = _save(tmp_path, model='future-company-vision-model')
    assert result['model'] == 'future-company-vision-model'
