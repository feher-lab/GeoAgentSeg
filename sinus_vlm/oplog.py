"""Operation records: one folder that says what was done, when, by whom, with what result.

``operation_records/YYYY-MM-DD.jsonl`` holds one JSON object per operation (for
programs); ``operation_records/YYYY-MM-DD.log`` holds the same line in readable form.
Recorded: sign-in/out, model and case changes, consent, settings, every message,
every segmentation with each pipeline stage and its result, every model call (role,
model, duration, token counts - never the content), applied/discarded/undone changes,
exports, command-line and evaluation runs, and errors.

Never recorded: API keys, passwords, prompts, model answers, image data. Long strings
are cut. Writing a record can never interrupt the operation it describes.
"""
import getpass
import json
import os
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'operation_records'
SECRET_WORDS = ('key', 'password', 'secret', 'token', 'authorization', 'prompt', 'content')
ALLOWED_WITH_SECRET_WORD = {'input_tokens', 'output_tokens', 'total_tokens', 'key_file', 'api_key_file'}
MAX_TEXT = 400
_lock = threading.Lock()
_context = threading.local()


def set_user(name):
    """Name attached to the following records of this thread (the signed-in account)."""
    _context.user = name


def _user():
    return getattr(_context, 'user', None) or os.environ.get('SINUS_OPERATOR') or getpass.getuser()


def _clean(value, depth=0):
    if isinstance(value, dict):
        if depth > 3:
            return '{...}'
        return {str(k): _clean(v, depth + 1) for k, v in value.items()
                if str(k) in ALLOWED_WITH_SECRET_WORD or not any(w in str(k).lower() for w in SECRET_WORDS)}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v, depth + 1) for v in list(value)[:30]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    text = str(value)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + '...'


def log(action, *, user=None, **details):
    """Append one operation. Returns the record (also when it could not be written)."""
    now = datetime.now().astimezone()
    record = dict(time=now.isoformat(timespec='seconds'), user=user or _user(), action=str(action),
                  **_clean({k: v for k, v in details.items() if v is not None}))
    try:
        ROOT.mkdir(parents=True, exist_ok=True)
        stem = ROOT / now.strftime('%Y-%m-%d')
        extras = '  '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in record.items()
                           if k not in ('time', 'user', 'action'))
        with _lock:
            with stem.with_suffix('.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            with stem.with_suffix('.log').open('a', encoding='utf-8') as handle:
                handle.write(f"{now.strftime('%H:%M:%S')}  {record['user']:<10}  {record['action']:<24}  {extras}\n")
    except OSError:
        pass
    return record
