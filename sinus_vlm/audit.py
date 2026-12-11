"""Local, credential-safe run journals and commercial API call records.

The current journal is scoped with ContextVar rather than a process-global run.
Logging errors deliberately propagate: a run must never report success while its
required processing record was silently lost. No HTTP request is retried here.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import RLock
from time import perf_counter, sleep
from uuid import uuid4
import json
import math
import re
import traceback


_CURRENT = ContextVar('sinus_vlm_run_audit', default=None)
_CALL = ContextVar('sinus_vlm_api_audit_call', default=None)
_REDACTED = '[REDACTED]'
_AUTH_FIELDS = frozenset({
    'apikey', 'authorization', 'proxyauthorization', 'xapikey', 'xgoogapikey',
    'accesstoken', 'refreshtoken', 'password', 'secret', 'clientsecret',
    'credential', 'credentials', 'cookie', 'setcookie', 'token',
})
_IMAGE_FIELDS = frozenset({'inlinedata', 'imageurl', 'imagedata', 'base64'})


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _field_name(value):
    return re.sub('[^a-z0-9]', '', str(value).lower())


def _safe_string(value, secrets):
    for secret in sorted(secrets, key=len, reverse=True):
        value = value.replace(secret, _REDACTED)
    value = re.sub(r'data:image/[\w.+-]+;base64,[A-Za-z0-9+/=\s]+',
                   '[IMAGE DATA OMITTED]', value, flags=re.IGNORECASE)
    # Provider envelopes should never echo image wire bytes into a journal.
    value = re.sub(r'(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{512,}={0,2}(?![A-Za-z0-9+/])',
                   '[BASE64 DATA OMITTED]', value)
    value = re.sub(r'(?i)(bearer\s+)[^\s\"\x27,;]+', r'\1[REDACTED]', value)
    # Raw HTTP/model text is retained even when invalid JSON. Filter common
    # credential fields here too, before structured parsing is possible.
    value = re.sub(r'''(?i)((?:["'](?:api[-_]?key|authorization|x-api-key|x-goog-api-key|access_token|refresh_token|password|client_secret|secret|cookie|set-cookie)["'])\s*:\s*)(["'])(.*?)\2''',
                   lambda match: match.group(1) + match.group(2) + _REDACTED + match.group(2), value)
    value = re.sub(r'''(?i)(["'](?:data|base64|image_data)["']\s*:\s*)(["'])(.*?)\2''',
                   lambda match: match.group(1) + match.group(2) + '[DATA OMITTED]' + match.group(2), value)
    return value


def sanitize(value, secrets=(), *, _seen=None):
    """Convert values to strict JSON without credentials or image payloads."""
    secrets = tuple(s for s in secrets if isinstance(s, str) and s)
    seen = set() if _seen is None else _seen
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return _safe_string(value, secrets)
    if isinstance(value, Path):
        return _safe_string(str(value), secrets)
    if isinstance(value, BaseException):
        return dict(type=type(value).__name__, message=_safe_string(str(value), secrets),
                    traceback=_safe_string(''.join(traceback.format_exception(value)), secrets))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return dict(type='bytes', size_bytes=len(value), omitted=True)
    if id(value) in seen:
        return '[CIRCULAR VALUE]'
    source_id = id(value)
    seen.add(source_id)
    try:
        if is_dataclass(value) and not isinstance(value, type):
            value = asdict(value)
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                name = _safe_string(str(key), secrets)
                field = _field_name(key)
                if field in _AUTH_FIELDS or field.endswith('apikey'):
                    result[name] = _REDACTED
                elif field in _IMAGE_FIELDS:
                    result[name] = '[IMAGE DATA OMITTED]'
                elif field == 'data' and isinstance(item, str):
                    result[name] = '[DATA OMITTED]'
                else:
                    result[name] = sanitize(item, secrets, _seen=seen)
            return result
        if isinstance(value, (list, tuple, set, frozenset)):
            return [sanitize(item, secrets, _seen=seen) for item in value]
        # Avoid converting CT arrays into millions of JSON values. numpy scalar
        # values still receive normal scalar representation through item().
        if hasattr(value, 'shape') and hasattr(value, 'dtype'):
            if getattr(value, 'ndim', None) == 0:
                return sanitize(value.item(), secrets, _seen=seen)
            return dict(type='array', shape=list(value.shape), dtype=str(value.dtype), omitted=True)
        if hasattr(value, 'isoformat'):
            return _safe_string(value.isoformat(), secrets)
        return _safe_string(str(value), secrets)
    finally:
        seen.discard(source_id)


def _atomic_json(path, value):
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                # Windows scanners/readers may briefly hold an existing JSON.
                # Retain atomic replacement and still propagate persistent errors.
                if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == 4:
                    raise
                sleep(.025 * 2**attempt)
    finally:
        temporary.unlink(missing_ok=True)


def get_audit():
    return _CURRENT.get()


def record_event(name, **data):
    audit = get_audit()
    if audit is not None:
        return audit.event(name, **data)
    return None


class RunAudit:
    """Append processing events and API records under ``output/logs``."""

    def __init__(self, output, secrets=(), run_metadata=None):
        self.output = Path(output)
        self.directory = self.output / 'logs'
        self.directory.mkdir(parents=True, exist_ok=True)
        # A reused directory must not silently replace an earlier run's record.
        if any(self.directory.iterdir()):
            raise ValueError('The run log directory is not empty; use a new output directory.')
        self._secrets = tuple(s for s in secrets if isinstance(s, str) and s)
        self._lock = RLock()
        self._events = []
        self._calls = 0
        self._started = perf_counter()
        self._run = dict(schema_version='1.0', run_id=str(uuid4()), status='running',
                         started_utc=_utc(), metadata=self.safe(run_metadata or {}),
                         event_count=0, api_call_count=0)
        self._write('run.json', self._run)
        self.event('run_started', metadata=run_metadata or {})

    def safe(self, value):
        return sanitize(value, self._secrets)

    def sanitize(self, value):
        return self.safe(value)

    def add_secret(self, secret):
        self.add_secrets(secret)

    def add_secrets(self, *secrets):
        # Add a selected per-agent credential before any corresponding record.
        with self._lock:
            self._secrets = tuple(dict.fromkeys(self._secrets + tuple(
                secret for secret in secrets if isinstance(secret, str) and secret)))

    def _write(self, filename, value):
        _atomic_json(self.directory / filename, self.safe(value))

    @contextmanager
    def activate(self):
        token = _CURRENT.set(self)
        try:
            yield self
        finally:
            _CURRENT.reset(token)

    def event(self, name, **data):
        with self._lock:
            event = self.safe(dict(sequence=len(self._events) + 1, time_utc=_utc(),
                                   elapsed_seconds=perf_counter() - self._started,
                                   event=str(name), data=data))
            # An append-only journal preserves completed events across crashes.
            with (self.directory / 'events.jsonl').open('a', encoding='utf-8', newline='\n') as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
            self._events.append(event)
            self._write('events.json', self._events)
            self._run['event_count'] = len(self._events)
            self._write('run.json', self._run)
            return event

    @contextmanager
    def stage(self, name, **data):
        start = perf_counter()
        self.event('stage_started', stage=name, **data)
        try:
            yield
        except BaseException as error:
            self.event('stage_failed', stage=name, duration_seconds=perf_counter() - start, error=error)
            raise
        else:
            self.event('stage_completed', stage=name, duration_seconds=perf_counter() - start)

    def finish(self, status, **data):
        with self._lock:
            self.event('run_finished', status=status, **data)
            self._run.update(self.safe(dict(status=status, completed_utc=_utc(),
                                          duration_seconds=perf_counter() - self._started,
                                          result=data)))
            self._write('run.json', self._run)

    def api_call(self, request, *, secrets=()):
        self.add_secrets(*secrets)
        with self._lock:
            self._calls += 1
            self._run['api_call_count'] = self._calls
            call_id = f'{self._calls:04d}_{uuid4().hex[:8]}'
            call = APICallAudit(self, call_id, request)
            self._write('run.json', self._run)
            self.event('api_call_started', call_id=call_id, request_path=str(call.directory / 'request.json'))
            return call


def image_metadata(path):
    """Describe exactly the locally saved image sent to a commercial model."""
    path = Path(path)
    data = path.read_bytes()
    result = dict(path=str(path.resolve()), sha256=sha256(data).hexdigest(), size_bytes=len(data))
    try:
        from PIL import Image
        with Image.open(path) as image:
            result.update(width=image.width, height=image.height, mode=image.mode, format=image.format)
    except (OSError, ValueError):
        result['image_metadata_error'] = 'Image format could not be inspected.'
    return result


class APICallAudit:
    def __init__(self, audit, call_id, request):
        self.audit = audit
        self.call_id = call_id
        self.directory = audit.directory / 'api_calls' / call_id
        self.directory.mkdir(parents=True)
        self._started = perf_counter()
        self._response = dict(call_id=call_id)
        self._summary = {k: request.get(k) for k in ('agent_role', 'role', 'provider', 'model', 'api_format', 'image_count')
                         if isinstance(request, dict) and request.get(k) is not None}
        _atomic_json(self.directory / 'request.json', audit.safe(dict(
            call_id=call_id, started_utc=_utc(), **request)))

    @contextmanager
    def activate(self):
        token = _CALL.set(self)
        try:
            yield self
        finally:
            _CALL.reset(token)

    def response(self, **data):
        with self.audit._lock:
            self._response.update(self.audit.safe(data))
            self._response['duration_seconds'] = perf_counter() - self._started
            _atomic_json(self.directory / 'response.json', self._response)

    def completed(self, **data):
        self.response(completed_utc=_utc(), status='completed', **data)
        self.audit.event('api_call_completed', call_id=self.call_id,
                         duration_seconds=perf_counter() - self._started, **data)
        from . import oplog
        oplog.log('model_call', call=self.call_id, job=self.audit.directory.parent.parent.name, status='completed',
                  seconds=round(perf_counter() - self._started, 1), usage=data.get('usage'),
                  http_status=data.get('http_status'), **self._summary)

    def failed(self, error):
        value = self.audit.safe(dict(call_id=self.call_id, status='failed', time_utc=_utc(),
                                    duration_seconds=perf_counter() - self._started, error=error))
        _atomic_json(self.directory / 'error.json', value)
        self.audit.event('api_call_failed', **value)
        from . import oplog
        oplog.log('model_call', call=self.call_id, job=self.audit.directory.parent.parent.name, status='failed',
                  seconds=round(perf_counter() - self._started, 1), error=type(error).__name__ if isinstance(error, BaseException) else str(error)[:200],
                  **self._summary)


def record_transport_response(**data):
    """Transport hook retains malformed HTTP bodies before adapter parsing."""
    call = _CALL.get()
    if call is not None:
        call.response(**data)
