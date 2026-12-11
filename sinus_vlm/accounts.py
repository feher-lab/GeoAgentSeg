"""Local accounts and per-user operation records.

The administrator creates accounts and hands out the passwords; users cannot
register themselves. Only salted PBKDF2 hashes are stored (config/accounts.json).
Every signed-in user gets a folder ``records/<username>/`` with an append-only
``activity.jsonl``: sign-in/out, cases opened, segmentations started, messages,
applied/discarded/undone changes, exports and model changes.

This identifies who did what on a shared workstation. It is not a network
security boundary: anyone with access to the project folder can read its files.

Command line (run from the project folder):
    python -m sinus_vlm.accounts create --count 50      # new accounts + password list
    python -m sinus_vlm.accounts reset user07           # new password for one account
    python -m sinus_vlm.accounts disable user07 | enable user07
    python -m sinus_vlm.accounts list
"""
import argparse
import csv
import hashlib
import hmac
import json
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS_FILE = PROJECT_ROOT / 'config' / 'accounts.json'
RECORDS_ROOT = PROJECT_ROOT / 'records'
PASSWORD_LIST = PROJECT_ROOT / 'accounts_to_distribute.csv'
ITERATIONS = 200_000
ALPHABET = 'ABCDEFGHJKMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789'   # no 0/O, 1/l/I
USERNAME = re.compile(r'[a-zA-Z][a-zA-Z0-9_-]{0,63}\Z')
ADMIN = 'admin'


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _hash(password, salt, iterations=None):
    iterations = iterations or ITERATIONS
    return hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), bytes.fromhex(salt), iterations).hex()


def load(path=None):
    path = Path(path or ACCOUNTS_FILE)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return data.get('accounts', {}) if isinstance(data, dict) else {}


def _save(accounts, path=None):
    path = Path(path or ACCOUNTS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(version=1, accounts=accounts), indent=2), encoding='utf-8')
    os.replace(temporary, path)


def new_password(length=10):
    return ''.join(secrets.choice(ALPHABET) for _ in range(length))


def _entry(password, role='user'):
    salt = secrets.token_hex(16)
    return dict(salt=salt, hash=_hash(password, salt), iterations=ITERATIONS, role=role, active=True, created=_now())


def verify(username, password, path=None):
    """The account record (with ``username``) when the password is right, else None."""
    account = load(path).get(str(username).strip())
    reference = account or dict(salt='00' * 16, hash='', iterations=ITERATIONS)      # same work for unknown users
    digest = _hash(str(password), reference['salt'], reference.get('iterations', ITERATIONS))
    if not account or not account.get('active', True) or not hmac.compare_digest(digest, account['hash']):
        return None
    return dict(username=str(username).strip(), role=account.get('role', 'user'))


def create(count=50, prefix='user', with_admin=True, path=None):
    """Add ``count`` accounts (and ``admin`` if missing); returns [(username, password, role)] for the new ones."""
    accounts = load(path)
    created = []
    if with_admin and ADMIN not in accounts:
        password = new_password(12)
        accounts[ADMIN] = _entry(password, 'admin')
        created.append((ADMIN, password, 'admin'))
    number, width = 1, max(2, len(str(count)))
    while len([c for c in created if c[2] == 'user']) < count:
        name = f'{prefix}{number:0{width}d}'
        number += 1
        if name in accounts:
            continue
        password = new_password()
        accounts[name] = _entry(password)
        created.append((name, password, 'user'))
    _save(accounts, path)
    return created


def reset(username, path=None):
    accounts = load(path)
    if username not in accounts:
        raise ValueError(f'Unknown account: {username}')
    password = new_password(12 if accounts[username].get('role') == 'admin' else 10)
    accounts[username] = dict(_entry(password, accounts[username].get('role', 'user')), active=accounts[username].get('active', True))
    _save(accounts, path)
    return password


def set_active(username, active, path=None):
    accounts = load(path)
    if username not in accounts:
        raise ValueError(f'Unknown account: {username}')
    accounts[username]['active'] = bool(active)
    _save(accounts, path)


def write_password_list(rows, path=None, append=False):
    """Plain-text list for the administrator to hand out. Keep it private; delete it after distribution."""
    path = Path(path or PASSWORD_LIST)
    fresh = not (append and path.is_file())
    with path.open('a' if not fresh else 'w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        if fresh:
            writer.writerow(['username', 'password', 'role', 'given_to'])
        for name, password, role in rows:
            writer.writerow([name, password, role, ''])
    return path


# ------------------------------------------------------------------- records
def user_folder(username):
    if not USERNAME.match(str(username)):
        raise ValueError('Invalid account name.')
    folder = RECORDS_ROOT / username
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def record(username, action, **details):
    """Append one operation to records/<username>/activity.jsonl. Never raises into the UI."""
    from . import oplog
    oplog.log(action, user=username, **details)
    try:
        line = json.dumps(dict(time=_now(), user=username, action=action,
                               **{k: v for k, v in details.items() if v is not None}), ensure_ascii=False, default=str)
        with (user_folder(username) / 'activity.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(line + '\n')
    except (OSError, ValueError):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description='Manage local accounts.')
    commands = parser.add_subparsers(dest='command', required=True)
    make = commands.add_parser('create'); make.add_argument('--count', type=int, default=50); make.add_argument('--prefix', default='user')
    for name in ('reset', 'disable', 'enable'):
        commands.add_parser(name).add_argument('username')
    commands.add_parser('list')
    args = parser.parse_args(argv)
    if args.command == 'create':
        rows = create(args.count, args.prefix)
        print(f'{len(rows)} accounts created. Passwords: {write_password_list(rows, append=True)}')
    elif args.command == 'reset':
        password = reset(args.username)
        print(f'New password for {args.username}: {write_password_list([(args.username, password, "reset")], append=True)}')
    elif args.command in ('disable', 'enable'):
        set_active(args.username, args.command == 'enable'); print('Done.')
    else:
        for name, account in sorted(load().items()):
            print(f"{name}\t{account.get('role', 'user')}\t{'active' if account.get('active', True) else 'disabled'}")


if __name__ == '__main__':
    main()
