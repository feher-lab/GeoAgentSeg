import json

import pytest

from sinus_vlm import local_interface as interface
from test_conversation import cfg


@pytest.mark.parametrize('change',[
    lambda d:d.pop('json_mode'),
    lambda d:d.update(unknown_field='fake-never-print'),
    lambda d:d.update(timeout=True),
    lambda d:d.update(timeout=float('nan')),
    lambda d:d.update(json_mode='true'),
    lambda d:d.update(api_key_file='also-a-key.txt'),
    lambda d:d.update(model=''),
    lambda d:d.update(role_models={'boundary':''}),
    lambda d:d.update(name=9),
    lambda d:d.update(api_format='unsupported'),
])
def test_fixed_interface_contract_rejects_invalid_configuration(tmp_path,change):
    path=cfg(tmp_path);data=json.loads(path.read_text(encoding='utf-8'));change(data)
    path.write_text(json.dumps(data),encoding='utf-8')
    status=interface.api_file_status(path,strict=True,check_key=True)
    assert not status['ready']
    assert 'fake-conversation-key' not in str(status) and 'fake-never-print' not in str(status)


def test_fixed_contract_supports_existing_profile_metadata_without_credential_echo(tmp_path):
    path=cfg(tmp_path);data=json.loads(path.read_text(encoding='utf-8'))
    data.update(id='profile-id',name='my profile',created_at='2026-10-28',updated_at='2026-10-28')
    path.write_text(json.dumps(data),encoding='utf-8')
    status=interface.api_file_status(path,strict=True,check_key=True)
    assert status['ready'] and status['model']=='vision-one'
    assert 'fake-conversation-key' not in str(status)


def test_fixed_contract_rejects_duplicate_fields_and_non_json_extension(tmp_path):
    path=cfg(tmp_path)
    path.write_text(path.read_text(encoding='utf-8').replace('{','{"model":"fake-secret",',1),encoding='utf-8')
    status=interface.api_file_status(path,strict=True)
    assert not status['ready'] and 'more than once' in status['message'] and 'fake-secret' not in str(status)
    other=tmp_path/'api.txt';other.write_text('{}',encoding='utf-8')
    assert not interface.api_file_status(other,strict=True)['ready']


def test_entry_reads_key_file_only_for_explicit_local_validation(tmp_path):
    path=cfg(tmp_path);data=json.loads(path.read_text(encoding='utf-8'))
    del data['api_key'];data['api_key_file']='key.txt'
    key=tmp_path/'key.txt';key.write_text('fake-file-key\nextra-line',encoding='utf-8')
    path.write_text(json.dumps(data),encoding='utf-8')
    assert interface.api_file_status(path,strict=True)['ready']
    assert not interface.api_file_status(path,strict=True,check_key=True)['ready']
    key.write_text('fake-file-key',encoding='utf-8')
    status=interface.api_file_status(path,strict=True,check_key=True)
    assert status['ready'] and 'fake-file-key' not in str(status)
