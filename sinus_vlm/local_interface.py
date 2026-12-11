"""Local UI settings contain paths, never copies of credentials."""
import json
from pathlib import Path

from . import config, profiles
from .jobs import write_json


SETTINGS_FILE = Path(__file__).resolve().parents[1] / 'config' / 'interface.local.json'

# The interactive entry has an explicit contract; legacy CLI configs remain valid.
INTERFACE_REQUIRED = ('provider', 'api_format', 'base_url', 'model', 'json_mode', 'timeout')
INTERFACE_METADATA = ('id', 'name', 'created_at', 'updated_at')
INTERFACE_EXAMPLE = dict(provider='openai', api_format='chat-completions',
    base_url='https://api.openai.com/v1', model='', api_key='', json_mode=True, timeout=180)
INTERFACE_SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'title': 'Local commercial VLM configuration for the segmentation interface',
    'type': 'object', 'additionalProperties': False,
    'required': list(INTERFACE_REQUIRED),
    'properties': {
        'provider': {'type': 'string', 'pattern': '^[a-z][a-z0-9_-]{0,63}$'},
        'api_format': {'enum': list(config.API_FORMATS)},
        'base_url': {'type': 'string', 'minLength': 1},
        'model': {'type': 'string', 'minLength': 1},
        'api_key': {'type': 'string', 'minLength': 1},
        'api_key_file': {'type': 'string', 'minLength': 1},
        'json_mode': {'type': 'boolean'},
        'timeout': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1800},
        'role_models': {'type': 'object', 'additionalProperties': {'type': 'string', 'minLength': 1}},
        'max_images': {'type': 'integer', 'minimum': 1, 'maximum': 64},
        'max_image_side': {'type': 'integer', 'minimum': 256, 'maximum': 8192},
        'extra_body': {'type': 'object'},
        **{name: {'type': 'string'} for name in INTERFACE_METADATA}},
    'description': 'Exactly one of api_key / api_key_file; both may be omitted only for a local or private-LAN base_url (e.g. Ollama, vLLM, LM Studio).',
    'not': {'required': ['api_key', 'api_key_file']}}


class InterfaceConfigError(ValueError):
    """Only controlled, credential-free format messages belong here."""


def _unique_object(pairs):
    value = {}
    for name, item in pairs:
        if name in value:
            raise InterfaceConfigError('A field appears more than once; keep each field once.')
        value[name] = item
    return value


def _reject_constant(value):
    raise InterfaceConfigError('NaN and Infinity are not allowed; use standard JSON numbers.')


def validate_interface_shape(data):
    if not isinstance(data, dict):
        raise InterfaceConfigError('The file must contain one JSON object.')
    missing = [name for name in INTERFACE_REQUIRED if name not in data]
    if missing:
        raise InterfaceConfigError('Missing required fields: ' + ', '.join(missing))
    allowed = (set(INTERFACE_REQUIRED) | set(INTERFACE_METADATA)
               | {'api_key', 'api_key_file', 'role_models', 'max_images', 'max_image_side', 'extra_body'})
    if set(data) - allowed:
        raise InterfaceConfigError('Contains fields that are not in the template; use the fixed format.')
    credentials = [name for name in ('api_key', 'api_key_file') if name in data]
    local = isinstance(data.get('base_url'), str) and config.is_local_endpoint(data['base_url'])
    if len(credentials) > 1 or (not credentials and not local):
        raise InterfaceConfigError('Give exactly one of api_key or api_key_file (both may be omitted only for a local or LAN model).')
    text_fields = ('provider', 'api_format', 'base_url', 'model', *credentials)
    if any(not isinstance(data[name], str) or not data[name].strip() for name in text_fields):
        raise InterfaceConfigError('provider, api_format, base_url, model and the key field must be non-empty strings.')
    if any(name in data and not isinstance(data[name], str) for name in INTERFACE_METADATA):
        raise InterfaceConfigError('Metadata fields must be strings.')
    if type(data['json_mode']) is not bool:
        raise InterfaceConfigError('json_mode must be true or false.')
    timeout = data['timeout']
    if type(timeout) not in (int, float) or not 0 < timeout <= 1800:
        raise InterfaceConfigError('timeout must be a number of seconds above 0 and at most 1800.')
    for name, low, high in (('max_images', 1, 64), ('max_image_side', 256, 8192)):
        if name in data and (type(data[name]) is not int or not low <= data[name] <= high):
            raise InterfaceConfigError(f'{name} must be an integer between {low} and {high}.')
    roles = data.get('role_models', {})
    if not isinstance(roles, dict) or any(not isinstance(v, str) or not v.strip() for v in roles.values()):
        raise InterfaceConfigError('role_models must map role names to local JSON paths.')


def _read_interface_file(path):
    if path.suffix.lower() != '.json':
        raise InterfaceConfigError('Choose a local file ending in .json.')
    if path.stat().st_size > 65536:
        raise InterfaceConfigError('The model JSON must be smaller than 64 KB.')
    data = json.loads(path.read_text(encoding='utf-8-sig'),
                      object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    validate_interface_shape(data)
    return data


def api_file_status(path, *, strict=False, check_key=False):
    resolved = ''
    try:
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise InterfaceConfigError('Choose the local JSON file first.')
        path = Path(str(path).strip().strip('"')).expanduser().resolve()
        resolved = str(path)
        data = _read_interface_file(path) if strict else json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(data, dict) and isinstance(data.get('model'), str) and not data['model'].isascii():
            raise InterfaceConfigError('"model" still holds the template placeholder. Replace it with the real model ID.')
        if isinstance(data, dict) and isinstance(data.get('api_key_file'), str) and data['api_key_file'].strip():
            key_path = config.resolve_key_path(data['api_key_file'], path.parent)
            state = config.key_file_status(key_path)
            if state != 'ok':
                raise InterfaceConfigError(f'The key file is {state.replace("_", " ")}: {key_path}. '
                                           'It must be a text file with the key on a single line.')
        cfg = config.validate_api_config(data, base_dir=path.parent, load_key=check_key)
        if cfg.api_key_file and config.key_file_status(cfg.api_key_file) != 'ok':
            raise ValueError('The key file named in the JSON is missing, empty or too large.')
        roles = data.get('role_models') or {}
        if not isinstance(roles, dict) or any(not isinstance(v, str) for v in roles.values()):
            raise ValueError('role_models must map role names to local JSON paths.')
        roles = {k: str((path.parent / v).resolve()) for k, v in roles.items()}
        return dict(ready=True, path=str(path), provider=cfg.provider, model=cfg.model,
                    role_models=roles, message='Read from the local JSON; the key is never shown.')
    except (OSError, ValueError, TypeError) as error:
        message = (str(error) if isinstance(error, InterfaceConfigError) and ('key file' in str(error) or 'placeholder' in str(error))
                   else 'The JSON does not match the required format: ' + str(error) if isinstance(error, InterfaceConfigError)
                   else 'This model JSON cannot be used. Check that the file exists and that the address, protocol, model and key fields are valid.')
        return dict(ready=False, path=resolved, provider=None, model=None, role_models={}, message=message)


def default_api_path():
    """Prefer the canonical file; reuse the sole valid saved file if needed."""
    if api_file_status(config.DEFAULT_CONFIG)['ready']:
        return str(config.DEFAULT_CONFIG.resolve())
    valid = [p for p in profiles.DEFAULT_PROFILES_ROOT.glob('*.json') if api_file_status(p)['ready']]
    return str(valid[0].resolve()) if len(valid) == 1 else str(config.DEFAULT_CONFIG.resolve())


def load_settings(path=None, *, discover_default=True):
    path = Path(path) if path is not None else SETTINGS_FILE
    defaults = dict(api_config_file=default_api_path() if discover_default else str(config.DEFAULT_CONFIG), doctor_id='dr_a')
    if path.exists():
        try:
            value = json.loads(path.read_text(encoding='utf-8-sig'))
            for name in defaults:
                if isinstance(value.get(name), str) and value[name].strip():
                    defaults[name] = value[name].strip()
        except (OSError, ValueError, TypeError, AttributeError):
            raise ValueError('The interface settings file config/interface.local.json cannot be read.') from None
    api_path = Path(defaults['api_config_file']).expanduser()
    if not api_path.is_absolute():
        api_path = path.resolve().parent / api_path
    defaults['api_config_file'] = str(api_path.resolve())
    return defaults


def save_settings(api_config_file, doctor_id, path=None):
    from .physician_memory import validate_doctor_id
    validate_doctor_id(doctor_id)
    # Path-only settings; no model/key payload is copied to this file.
    value = dict(api_config_file=str(Path(api_config_file).expanduser().resolve()), doctor_id=doctor_id)
    write_json(Path(path) if path is not None else SETTINGS_FILE, value)
    return value


def list_models(extra=()):
    """Every model JSON in the ``models`` folder (plus ``extra`` paths), with its status.

    This is the whole model setup: drop JSON files into ``models``. Nothing is read
    from sub-folders (``models/templates`` holds the templates). Keys are not loaded.
    """
    folder = config.MODELS_DIR
    paths = sorted(folder.glob('*.json')) if folder.is_dir() else []
    seen = {p.resolve() for p in paths}
    for item in extra:
        item = Path(str(item))
        if item.is_file() and item.resolve() not in seen:
            paths.append(item); seen.add(item.resolve())
    rows = []
    for path in paths:
        info = api_file_status(path, strict=True)
        rows.append(dict(info, name=path.name, path=str(path.resolve())))
    return rows


def adopt_previous_model():
    """One-time move to the ``models`` folder: copy the model file used before, if any.

    Returns the new path or None. The file is copied by code and never displayed.
    """
    import shutil
    folder = config.MODELS_DIR
    if folder.is_dir() and any(folder.glob('*.json')):
        return None
    try:
        previous = load_settings(discover_default=False).get('api_config_file')
    except ValueError:
        previous = None
    candidates = [Path(previous)] if previous else []
    candidates += [config.PROJECT_ROOT / 'config' / 'model.json', config.DEFAULT_CONFIG]
    for source in candidates:
        if source.is_file() and api_file_status(source, strict=True)['ready']:
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / (source.name if source.name not in ('api.local.json',) else 'model.json')
            shutil.copy2(source, target)
            if api_file_status(target, strict=True)['ready']:
                return str(target.resolve())
            target.unlink(missing_ok=True)      # e.g. a relative path inside it no longer resolves
    return None
