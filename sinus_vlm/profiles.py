"""Local API profiles with separate credentials and secret-free UI metadata.

The display name is data, never part of a filename. Each profile is stored in an
atomic UUID-named JSON file under the local config directory. Listing profiles
never returns their API keys. This module never calls a commercial API.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID, NAMESPACE_URL, uuid4, uuid5

from . import config
from .providers import PROVIDERS


DEFAULT_PROFILES_ROOT = Path(__file__).resolve().parent.parent / 'config' / 'profiles'
_API_FIELDS = ('api_key', 'base_url', 'model', 'json_mode', 'timeout', 'provider', 'api_format')
_FORMATS = ('chat-completions', 'anthropic-messages', 'gemini-generate-content')


def _root(root=None):
    return Path(root if root is not None else DEFAULT_PROFILES_ROOT).resolve()


def _profile_path(profile_id, root=None):
    try:
        valid = isinstance(profile_id, str) and str(UUID(profile_id)) == profile_id
    except (ValueError, AttributeError):
        valid = False
    if not valid:
        raise ValueError('配置 ID 无效，请重新选择已保存的配置。')
    folder = _root(root)
    path = folder / f'{profile_id}.json'
    # Do not follow a malicious profile symlink outside the selected root.
    if path.resolve().parent != folder:
        raise ValueError('配置路径超出本地配置目录。')
    return path


def _read_record(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        raise ValueError('本地配置不存在，请重新选择或新建配置。') from None
    except (ValueError, OSError):
        raise ValueError('本地配置无法读取，请检查文件是否为有效 JSON。') from None
    if not isinstance(value, dict):
        raise ValueError('本地配置必须是 JSON 对象。')
    if value.get('id') != path.stem:
        raise ValueError('本地配置 ID 与文件名不一致。')
    if not isinstance(value.get('name'), str) or not value['name'].strip():
        raise ValueError('本地配置缺少显示名称。')
    return value


def _public(record, path):
    """Build an explicit metadata allowlist, including no credential fields."""
    return {
        'id': record['id'],
        'name': record['name'],
        'provider': record.get('provider', 'custom'),
        'model': record.get('model', ''),
        'base_url': record.get('base_url', ''),
        'json_mode': record.get('json_mode', True),
        'timeout': record.get('timeout', 180),
        'api_format': record.get('api_format', 'chat-completions'),
        # A key file is checked by metadata only; its content is never read here.
        'key_source': 'file' if record.get('api_key_file') else 'inline',
        'api_key_file': record.get('api_key_file') or None,
        'key_present': (config.key_file_status(record['api_key_file']) == 'ok' if record.get('api_key_file')
                        else isinstance(record.get('api_key'), str) and bool(record['api_key'].strip())),
        'config_path': str(path),
        'updated_at': record.get('updated_at'),
    }


def list_profiles(root=None):
    """Return UI metadata for valid local records; no API key is returned."""
    folder = _root(root)
    if not folder.exists():
        return []
    profiles = []
    for candidate in folder.glob('*.json'):
        try:
            path = _profile_path(candidate.stem, folder)
            record = _read_record(path)
            config.validate_api_config(record, load_key=False)
            profiles.append(_public(record, path))
        except ValueError:
            # Incomplete/unrelated files must not prevent editing good profiles.
            continue
    return sorted(profiles, key=lambda item: (item['name'].casefold(), item['provider'], item['model'], item['id']))


def public_profile(profile_id, root=None):
    path = _profile_path(profile_id, root)
    record = _read_record(path)
    config.validate_api_config(record, load_key=False)
    return _public(record, path)


def load_profile(profile_id, root=None):
    """Load the secret-bearing APIConfig only for a selected runtime action."""
    path = _profile_path(profile_id, root)
    return config.validate_api_config(_read_record(path))


def _endpoint(value):
    parsed = urlsplit(value.strip())
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip('/'), parsed.query, parsed.fragment))


def _write_record(path, record):
    """Validate before writing and keep the previous file on every failure."""
    config.validate_api_config(record, load_key=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.profile-', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def save_profile(name, provider, api_key, base_url, model, json_mode=True, timeout=180,
                 profile_id=None, root=None, api_format=None, api_key_file=None):
    """Save a profile and return only its public metadata.

    ``api_key_file`` stores only the path of a one-line UTF-8 text file holding
    this company's key; the file is read (and validated) by code, never copied
    into the profile. Otherwise an inline key is stored. Empty inline keys
    preserve an existing inline key only when provider, endpoint and protocol
    are unchanged. Repeated display names are allowed; IDs remain distinct.
    """
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120:
        raise ValueError('请输入 1–120 字的配置名称。')
    if not isinstance(provider, str) or provider not in PROVIDERS:
        raise ValueError('请选择支持的公司，或选择自定义兼容接口。')
    if not isinstance(api_key, str) or not isinstance(base_url, str) or not isinstance(model, str):
        raise ValueError('API key、地址及模型 ID 必须为文本。')
    selected_format = api_format if api_format is not None else PROVIDERS[provider]['api_format']
    if selected_format not in _FORMATS:
        raise ValueError('请选择支持的 API 接口类型。')

    is_update = profile_id is not None
    profile_id = profile_id if is_update else str(uuid4())
    path = _profile_path(profile_id, root)
    old = _read_record(path) if is_update else {}
    if old:
        config.validate_api_config(old, load_key=False)
    key = api_key.strip()
    if api_key_file not in (None, ''):
        if key:
            raise ValueError('选择了“从文本文件读取 key”时，请不要再直接填写 key。')
        key_path = config.resolve_key_path(api_key_file)
        config.read_key_file(key_path)  # validate format now; content is not stored
        values = dict(api_key_file=str(key_path), base_url=base_url.strip(), model=model.strip(),
                      json_mode=json_mode, timeout=timeout, provider=provider, api_format=selected_format)
        validated = config.validate_api_config(values, load_key=False)
        values.update(base_url=validated.base_url, model=validated.model)
        return _store(path, values, profile_id, name, old)
    if not key and old.get('api_key_file'):
        raise ValueError('这套配置原来从文件读取 key；改为直接填写时请输入 key。')
    if not key and old:
        same_target = (
            old.get('provider', 'custom') == provider
            and _endpoint(old.get('base_url', '')) == _endpoint(base_url)
            and old.get('api_format', 'chat-completions') == selected_format
        )
        if not same_target:
            raise ValueError('公司、API 地址或接口类型已更改，请输入该服务对应的新 API key。')
        key = old.get('api_key', '')

    values = dict(api_key=key, base_url=base_url.strip(), model=model.strip(),
                  json_mode=json_mode, timeout=timeout, provider=provider, api_format=selected_format)
    validated = config.validate_api_config(values)
    # Persist the validator's normalized values, retaining future optional fields.
    values.update(base_url=validated.base_url, model=validated.model, api_key=validated.api_key)
    return _store(path, values, profile_id, name, old)


def _store(path, values, profile_id, name, old):
    now = datetime.now(timezone.utc).isoformat()
    record = dict(values, id=profile_id, name=name.strip(), created_at=old.get('created_at', now), updated_at=now)
    if old.get('migration_source'):
        record['migration_source'] = old['migration_source']
    _write_record(path, record)
    return _public(record, path)


def _legacy_provider(value):
    provider = value.get('provider')
    if provider and provider != 'custom':
        return provider
    host = urlsplit(value.get('base_url', '')).hostname or ''
    exact_hosts = {
        'api.openai.com': 'openai', 'api.anthropic.com': 'anthropic',
        'generativelanguage.googleapis.com': 'google', 'api.deepseek.com': 'deepseek',
        'open.bigmodel.cn': 'zhipu', 'dashscope.aliyuncs.com': 'qwen',
        'dashscope-intl.aliyuncs.com': 'qwen',
    }
    return exact_hosts.get(host.lower(), 'custom')


def migrate_legacy(path=None, root=None):
    """Import a valid old config once without changing or deleting its source.

    Missing, incomplete or invalid legacy files simply yield None. A nonsecret
    source fingerprint on the profile makes subsequent calls idempotent.
    """
    source = Path(path if path is not None else config.DEFAULT_CONFIG).resolve()
    marker = hashlib.sha256(str(source).casefold().encode('utf-8')).hexdigest()
    folder = _root(root)
    if folder.exists():
        for candidate in folder.glob('*.json'):
            try:
                profile_path = _profile_path(candidate.stem, folder)
                record = _read_record(profile_path)
                if record.get('migration_source') == marker:
                    config.validate_api_config(record)
                    return _public(record, profile_path)
            except ValueError:
                continue
    try:
        legacy = json.loads(source.read_text(encoding='utf-8-sig'))
        if not isinstance(legacy, dict):
            return None
        config.validate_api_config(legacy)
        provider = _legacy_provider(legacy)
        if provider not in PROVIDERS:
            provider = 'custom'
        api_format = legacy.get('api_format')
        if api_format is None or (api_format == 'chat-completions' and provider in ('anthropic', 'google')):
            api_format = PROVIDERS[provider]['api_format']
        now = datetime.now(timezone.utc).isoformat()
        profile_id = str(uuid5(NAMESPACE_URL, 'sinus-vlm-legacy:' + marker))
        target = _profile_path(profile_id, folder)
        if target.exists():
            # Never overwrite an unrelated record, even in this improbable case.
            return None
        record = {key: legacy[key] for key in _API_FIELDS if key in legacy}
        record.update(id=profile_id, name='原有 API 配置', provider=provider, api_format=api_format,
                      json_mode=legacy.get('json_mode', True), timeout=legacy.get('timeout', 180),
                      created_at=now, updated_at=now, migration_source=marker)
        validated = config.validate_api_config(record)
        record.update(api_key=validated.api_key, base_url=validated.base_url, model=validated.model)
    except (ValueError, OSError, TypeError):
        return None
    _write_record(target, record)
    return _public(record, target)


def find_profile(reference, root=None):
    """Resolve a saved profile by UUID or exact (case-insensitive) display name.

    Returns public metadata (no key). Ambiguous names must be given by ID.
    """
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError('请提供已保存配置的名称或 ID。')
    reference = reference.strip()
    saved = list_profiles(root)
    for item in saved:
        if item['id'] == reference:
            return item
    matches = [item for item in saved if item['name'].casefold() == reference.casefold()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f'有 {len(matches)} 套配置都叫“{reference}”，请改用配置 ID（--list-profiles 可查看）。')
    raise ValueError(f'找不到名为“{reference}”的已保存配置；可先在界面保存，或用 --list-profiles 查看。')
