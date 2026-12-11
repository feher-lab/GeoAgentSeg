"""Accounts created by the administrator and per-user operation records."""
import csv
import json

import pytest

from sinus_vlm import accounts


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(accounts, 'ACCOUNTS_FILE', tmp_path / 'config' / 'accounts.json')
    monkeypatch.setattr(accounts, 'RECORDS_ROOT', tmp_path / 'records')
    monkeypatch.setattr(accounts, 'PASSWORD_LIST', tmp_path / 'list.csv')
    monkeypatch.setattr(accounts, 'ITERATIONS', 1000)


def test_create_fifty_accounts_stores_hashes_only_and_every_password_works():
    rows = accounts.create(50)
    assert [r[0] for r in rows][:3] == ['admin', 'user01', 'user02'] and rows[-1][0] == 'user50' and len(rows) == 51
    assert len({r[1] for r in rows}) == 51
    stored = accounts.ACCOUNTS_FILE.read_text(encoding='utf-8')
    assert not any(password in stored for _, password, _ in rows)
    assert all(accounts.verify(name, password)['role'] == role for name, password, role in rows)
    assert accounts.verify('user01', rows[2][1]) is None and accounts.verify('nobody', 'x') is None
    more = accounts.create(2)                                   # adding later never touches existing accounts
    assert [r[0] for r in more] == ['user51', 'user52'] and accounts.verify(rows[1][0], rows[1][1])


def test_password_list_reset_and_disable():
    rows = accounts.create(2)
    path = accounts.write_password_list(rows)
    listed = list(csv.DictReader(path.open(encoding='utf-8-sig')))
    assert [r['username'] for r in listed] == ['admin', 'user01', 'user02'] and listed[1]['password'] == rows[1][1]
    fresh = accounts.reset('user01')
    assert accounts.verify('user01', rows[1][1]) is None and accounts.verify('user01', fresh)
    accounts.set_active('user01', False)
    assert accounts.verify('user01', fresh) is None
    accounts.set_active('user01', True)
    assert accounts.verify('user01', fresh)
    with pytest.raises(ValueError):
        accounts.reset('ghost')


def test_each_user_gets_an_own_append_only_record_folder():
    accounts.record('user01', 'segmentation_started', ct='P001_img.nrrd', job='j1', empty=None)
    accounts.record('user01', 'exported', file='mask.nii.gz')
    accounts.record('user02', 'signed_in')
    lines = [json.loads(x) for x in (accounts.RECORDS_ROOT / 'user01' / 'activity.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [x['action'] for x in lines] == ['segmentation_started', 'exported'] and lines[0]['ct'] == 'P001_img.nrrd'
    assert 'empty' not in lines[0] and all(x['user'] == 'user01' and x['time'] for x in lines)
    assert (accounts.RECORDS_ROOT / 'user02' / 'activity.jsonl').exists()
    accounts.record('../escape', 'x')                            # invalid names are ignored, nothing is written outside
    assert sorted(p.name for p in accounts.RECORDS_ROOT.iterdir()) == ['user01', 'user02']
