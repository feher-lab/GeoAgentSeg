"""Local-file-only API credentials. Never serialize this object into results."""
import json
from pathlib import Path
from dataclasses import dataclass, field
from urllib.parse import urlparse
import os
import tempfile
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / 'config' / 'api.local.json'
MODELS_DIR = PROJECT_ROOT / 'models'
API_FORMATS=('chat-completions','anthropic-messages','gemini-generate-content')


@dataclass(frozen=True)
class APIConfig:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    json_mode: bool = True
    timeout: float = 180
    provider: str = 'custom'
    api_format: str = 'chat-completions'
    # Where the key came from when it lives in its own text file (path only).
    api_key_file: str | None = None
    # Optional per-model limits: images per request and longest image side (px).
    # Requests with more/larger images are tiled/downscaled before sending.
    max_images: int | None = None
    max_image_side: int | None = None
    # Provider-specific request fields merged into every chat-completions body, e.g.
    # {"thinking": {"type": "disabled"}} for DeepSeek. Core fields cannot be overridden.
    extra_body: dict | None = field(default=None, hash=False, compare=False)


def is_local_endpoint(url):
    """True for this computer or a private LAN host (local Ollama / vLLM / LM Studio)."""
    import ipaddress
    host=(urlparse(url).hostname or '').lower()
    if host in ('localhost',) or host.endswith('.local') or host.endswith('.localhost'):
        return True
    try:
        ip=ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


KEY_FILE_MAX_BYTES = 8192


def resolve_key_path(value, base_dir=None):
    if not isinstance(value, str) or not value.strip() or '\x00' in value:
        raise ValueError('api_key_file must be a local text-file path.')
    path = Path(value.strip().strip('"')).expanduser()
    if not path.is_absolute() and base_dir is not None:
        local = Path(base_dir) / path
        # A model JSON can be moved between folders: a relative key path is tried next
        # to the JSON first, then from the project folder, then by name in keys/.
        for candidate in (local, PROJECT_ROOT / path, PROJECT_ROOT / 'keys' / path.name):
            if candidate.is_file():
                return candidate.resolve()
        path = local
    return path.resolve()


def key_file_status(path):
    """'ok' | 'missing' | 'empty' | 'too_large' from file metadata only (never the content)."""
    try:
        size = Path(path).stat().st_size
    except OSError:
        return 'missing'
    if size == 0:
        return 'empty'
    return 'too_large' if size > KEY_FILE_MAX_BYTES else 'ok'


def read_key_file(path):
    """Read one API key from a UTF-8 text file. Errors never include file content."""
    path = Path(path)
    status = key_file_status(path)
    if status == 'missing':
        raise ValueError(f'找不到 key 文件：{path}')
    if status == 'too_large':
        raise ValueError(f'key 文件过大，应只包含一行 key：{path}')
    try:
        text = path.read_text(encoding='utf-8-sig')
    except (OSError, UnicodeError):
        raise ValueError(f'无法读取 key 文件（需为 UTF-8 文本）：{path}') from None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f'key 文件应只包含一行 key（当前为 {len(lines)} 行非空内容）：{path}')
    if lines[0].startswith('{'):
        raise ValueError(f'key 文件只写 key 本身，不要写 JSON：{path}')
    return lines[0]


def load_api_config(path=None):
    path=Path(path) if path else DEFAULT_CONFIG
    try:
        value=json.loads(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        raise ValueError(f'API config file not found: {path}. Copy a template from models/templates into models and fill it in.') from None
    except (ValueError, OSError):
        raise ValueError('Cannot read API config. Use a valid UTF-8 JSON file.') from None
    return validate_api_config(value, base_dir=path.resolve().parent)


def validate_api_config(value, *, base_dir=None, load_key=True):
    """Validate a config dict; the key is inline ``api_key`` or ``api_key_file``.

    With ``load_key=False`` a key file is only checked by metadata and the returned
    APIConfig carries an empty key (for listings that must not read secrets).
    """
    if not isinstance(value,dict):
        raise ValueError('API config must be a JSON object.')
    for key in ('base_url','model'):
        if not isinstance(value.get(key),str) or not value[key].strip():
            raise ValueError(f'Fill {key} in the local API config file first.')
    key_file=None
    keyless=value.get('api_key_file') in (None,'') and value.get('api_key') in (None,'')
    if keyless and is_local_endpoint(value['base_url']):
        api_key=''   # local model servers usually need no key
    elif value.get('api_key_file') not in (None,''):
        if isinstance(value.get('api_key'),str) and value['api_key'].strip():
            raise ValueError('api_key 与 api_key_file 只能二选一。')
        key_file=resolve_key_path(value['api_key_file'],base_dir)
        api_key=read_key_file(key_file) if load_key else ''
        key_file=str(key_file)
    else:
        if not isinstance(value.get('api_key'),str) or not value['api_key'].strip():
            raise ValueError('Fill api_key (or api_key_file) in the local API config file first.')
        api_key=value['api_key']
    if '\r' in api_key or '\n' in api_key:
        raise ValueError('API key must be a single line.')
    parsed=urlparse(value['base_url'])
    secure=parsed.scheme=='https' or (parsed.scheme=='http' and is_local_endpoint(value['base_url']))
    if not secure or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('API base_url must be an HTTPS root URL (plain http only for this computer or a private LAN host), without credentials/query/fragment.')
    limits={}
    for name,low,high in (('max_images',1,64),('max_image_side',256,8192)):
        item=value.get(name)
        if item is not None and (type(item) is not int or not low<=item<=high):
            raise ValueError(f'{name} must be an integer in [{low},{high}].')
        limits[name]=item
    extra=value.get('extra_body')
    if extra is not None:
        if not isinstance(extra,dict) or len(json.dumps(extra))>2000:
            raise ValueError('extra_body must be a small JSON object.')
        blocked={'model','messages','input','contents','stream','tools','response_format'} & set(extra)
        if blocked:
            raise ValueError('extra_body cannot set: '+', '.join(sorted(blocked)))
    limits['extra_body']=extra or None
    if type(value.get('json_mode',True)) is not bool:
        raise ValueError('json_mode must be true or false.')
    timeout=value.get('timeout',180)
    if type(timeout) not in (int,float) or not 0 < timeout <= 1800:
        raise ValueError('timeout must be in (0,1800] seconds.')
    provider=value.get('provider','custom')
    if not isinstance(provider,str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,63}',provider):
        raise ValueError('provider must be a lowercase provider identifier.')
    api_format=value.get('api_format','chat-completions')
    if api_format not in API_FORMATS:
        raise ValueError('Unsupported commercial API format.')
    return APIConfig(api_key.strip(),value['base_url'].rstrip('/'),value['model'].strip(),
                     value.get('json_mode',True),timeout,provider,api_format,key_file,**limits)


def save_api_config(path,api_key,base_url,model,json_mode=True,timeout=180,*,
                    provider='custom',api_format='chat-completions'):
    """Preserve a blank key only for the same provider, endpoint and protocol."""
    path=Path(path).resolve()
    old={}
    if path.exists():
        try:
            old=json.loads(path.read_text(encoding='utf-8-sig'))
        except (ValueError,OSError):
            raise ValueError('现有配置无法读取，请先修正 JSON 或选择新的配置路径。') from None
    if not isinstance(old,dict):
        raise ValueError('现有配置必须是 JSON 对象。')
    if not all(isinstance(value,str) for value in (api_key,base_url,model)):
        raise ValueError('Key, base URL and model must be strings.')
    def endpoint(value):
        if not isinstance(value,str): return ''
        parsed=urlparse(value.strip().rstrip('/'))
        return parsed._replace(scheme=parsed.scheme.lower(),netloc=parsed.netloc.lower()).geturl()
    if not api_key.strip() and old.get('api_key'):
        if (old.get('provider','custom')!=provider or endpoint(old.get('base_url',''))!=endpoint(base_url)
                or old.get('api_format','chat-completions')!=api_format):
            raise ValueError('更换服务商、接口地址或协议时必须重新填写该服务的 API key，不能沿用其他服务的密钥。')
    values=dict(api_key=api_key.strip() or old.get('api_key',''),base_url=base_url.strip(),
                model=model.strip(),json_mode=json_mode,timeout=timeout,provider=provider,api_format=api_format)
    validate_api_config(values)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
            prefix='.api-config-',suffix='.tmp',delete=False) as f:
            temporary=Path(f.name)
            f.write(json.dumps(values,ensure_ascii=False,indent=2)+'\n')
        os.replace(temporary,path)
    finally:
        if temporary is not None and temporary.exists(): temporary.unlink()
    return path
