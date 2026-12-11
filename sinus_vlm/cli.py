"""CMD-friendly entry point. Credentials remain in memory and never in run inputs."""
import argparse
import getpass
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

from .config import API_FORMATS, DEFAULT_CONFIG, load_api_config, validate_api_config
from .pipeline import run
from .providers import PROVIDERS


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROVIDER_ALIASES = {'gemini': 'google', 'claude': 'anthropic'}
SECRET_FIELDS = {'api_key', 'authorization', 'x-api-key', 'x-goog-api-key'}


def _redact(value, secrets):
    if isinstance(value, dict):
        return {key: '[REDACTED]' if str(key).lower() in SECRET_FIELDS
                else _redact(item, secrets) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_redact(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in sorted({key for key in secrets if key}, key=len, reverse=True):
            value = value.replace(secret, '[REDACTED]')
    return value


class SafeArgumentParser(argparse.ArgumentParser):
    """Keep an explicitly supplied key out of argparse's error messages, too."""
    secrets = ()

    def error(self, message):
        super().error(_redact(message, self.secrets))


def _provider(value):
    value = PROVIDER_ALIASES.get(value.lower(), value.lower())
    if value not in PROVIDERS:
        raise argparse.ArgumentTypeError('Unknown provider; use --list-providers.')
    return value


def build_parser(argv=None):
    parser = SafeArgumentParser(description='Commercial VLM maxillary sinus air-space segmentation')
    values = list(sys.argv[1:] if argv is None else argv)
    keys = []
    for index, value in enumerate(values):
        if value == '--api-key' and index + 1 < len(values):
            keys.append(values[index + 1])
        elif value.startswith('--api-key='):
            keys.append(value.partition('=')[2])
    parser.secrets = tuple(keys)
    parser.add_argument('--ct', help='Local NIfTI CT path')
    parser.add_argument('--out', help='New output directory; default: project/results/CLI_<UTC timestamp>')
    parser.add_argument('--mode', choices=['prepare', 'manual', 'vlm'], default='vlm')
    parser.add_argument('--threshold', type=float, default=-300)
    parser.add_argument('--opening-mm', type=float, default=3.0, help='Only for --candidate-method opening')
    parser.add_argument('--candidate-method', choices=['watershed', 'opening'], default='watershed',
                        help='watershed (default, recommended) or the original opening method')
    parser.add_argument('--intensity-offset', type=float, default=0,
                        help='PhantomCT example: -1000; this is a calibration assumption')
    parser.add_argument('--selection', help='Reviewed selection JSON for manual mode')
    parser.add_argument('--doctor-id', help='Optional local pseudonymous physician memory ID, e.g. dr_a')
    parser.add_argument('--instruction',default='',help='Optional text instruction within the fixed maxillary air-space target')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--config', help='Local API JSON; default: config/api.local.json')
    source.add_argument('--profile', help='Saved GUI profile (name or ID) as the default model; see --list-profiles')
    parser.add_argument('--role-model', action='append', default=[], metavar='ROLE=PROFILE',
                        help='Use another model for one agent role; PROFILE is a saved profile name/ID or an API '
                             'JSON path. Roles: identifier, workflow agent IDs (see --show-workflow), '
                             'anatomy_review. Repeatable.')
    parser.add_argument('--provider', type=_provider,
                        help='Provider/company ID; gemini and claude are accepted aliases')
    parser.add_argument('--model', help='Vision-capable API model ID')
    keys_group = parser.add_mutually_exclusive_group()
    keys_group.add_argument('--api-key', help='API key (visible in shell history/process arguments)')
    keys_group.add_argument('--api-key-file', help='UTF-8 plain-text file containing one key; use --config for JSON')
    keys_group.add_argument('--prompt-key', action='store_true', help='Read API key with hidden keyboard input')
    parser.add_argument('--base-url', help='HTTPS API root override')
    parser.add_argument('--api-format', choices=API_FORMATS)
    parser.add_argument('--timeout', type=float, help='Request timeout in seconds (maximum 1800)')
    json_group = parser.add_mutually_exclusive_group()
    json_group.add_argument('--json-mode', dest='json_mode', action='store_true')
    json_group.add_argument('--no-json-mode', dest='json_mode', action='store_false')
    parser.set_defaults(json_mode=None)
    parser.add_argument('--workflow', help='Local workflow JSON with configurable refinement agents')
    parser.add_argument('--allow-upload', action='store_true', help='Send CT-derived images to the selected API')
    info = parser.add_mutually_exclusive_group()
    info.add_argument('--list-providers', action='store_true', help='Print provider presets without making API calls')
    info.add_argument('--list-profiles', action='store_true', help='Print saved GUI model profiles (never their keys)')
    info.add_argument('--list-agents', action='store_true', help='Print agent types without CT/key/API calls')
    info.add_argument('--show-workflow', action='store_true', help='Print the default or --workflow configuration')
    return parser


def _read_values(path, required):
    if not path.exists() and not required:
        return {}
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, UnicodeError, ValueError):
        raise ValueError('Cannot read API config. Use a valid UTF-8 JSON file.') from None
    if not isinstance(value, dict):
        raise ValueError('API config must be a JSON object.')
    return value


def _profile_reference(value):
    """An existing API JSON path, else a saved GUI profile name/ID -> its file."""
    from . import profiles
    candidate = Path(value)
    if candidate.suffix.lower() == '.json' and candidate.is_file():
        return str(candidate.resolve())
    return profiles.find_profile(value)['config_path']


def parse_role_models(values, workflow_file=None):
    """Parse repeated ROLE=PROFILE flags and validate roles against the workflow."""
    from .model_plan import normalize_overrides, validate_overrides
    from .workflow import load_workflow
    pairs = []
    for value in values or ():
        role, sep, reference = value.partition('=')
        if not sep or not role.strip() or not reference.strip():
            raise ValueError('--role-model must look like ROLE=PROFILE, e.g. anatomy_review="Claude 复核".')
        pairs.append((role.strip(), _profile_reference(reference.strip())))
    overrides = normalize_overrides(pairs)
    if overrides:
        validate_overrides(overrides, load_workflow(workflow_file))
    return overrides


def resolve_api_config(args):
    """Apply explicit flags over file values, then company presets, entirely in memory."""
    config_file = args.config
    if getattr(args, 'profile', None):
        config_file = _profile_reference(args.profile)
    has_key = args.api_key is not None or args.api_key_file is not None or args.prompt_key
    overrides = has_key or any(getattr(args, name) is not None for name in
                              ('provider', 'model', 'base_url', 'api_format', 'timeout', 'json_mode'))
    if not overrides:
        return load_api_config(config_file)

    path = Path(config_file) if config_file else DEFAULT_CONFIG
    previous = _read_values(path, required=config_file is not None)
    provider = args.provider or previous.get('provider', 'custom')
    if provider not in PROVIDERS:
        raise ValueError('Unknown provider in config; select a provider with --provider.')
    preset = PROVIDERS[provider]
    provider_changed = bool(previous) and provider != previous.get('provider', 'custom')
    same_provider = previous if not provider_changed else {}
    values = {
        'provider': provider,
        'base_url': args.base_url if args.base_url is not None else same_provider.get('base_url') or preset['base_url'],
        'api_format': args.api_format if args.api_format is not None else same_provider.get('api_format') or preset['api_format'],
        'model': args.model if args.model is not None else same_provider.get('model') or next(iter(preset['models']), ''),
        'timeout': args.timeout if args.timeout is not None else same_provider.get('timeout', 180),
        'json_mode': args.json_mode if args.json_mode is not None else same_provider.get('json_mode', preset['json_mode']),
        'api_key': previous.get('api_key', ''),
        'api_key_file': previous.get('api_key_file'),
    }
    had_key = bool(previous.get('api_key') or previous.get('api_key_file'))
    endpoint_changed = (had_key and
                        str(values['base_url']).rstrip('/') != str(previous.get('base_url', '')).rstrip('/'))
    protocol_changed = had_key and values['api_format'] != previous.get('api_format', 'chat-completions')
    if not has_key and (provider_changed or endpoint_changed or protocol_changed):
        raise ValueError('Changing provider, endpoint or protocol requires an explicit new key: --prompt-key, --api-key-file or --api-key.')

    if args.api_key_file is not None:
        try:
            key = Path(args.api_key_file).read_text(encoding='utf-8-sig').strip()
        except (OSError, UnicodeError):
            raise ValueError('Cannot read API key file; use a UTF-8 plain-text file.') from None
        if key.startswith('{'):
            raise ValueError('API key file must contain only the key. Use --config for API JSON.')
        values['api_key'] = key
    elif args.prompt_key:
        values['api_key'] = getpass.getpass('API key (hidden): ').strip()
    elif args.api_key is not None:
        values['api_key'] = args.api_key.strip()
    if has_key or provider_changed:
        values['api_key_file'] = None  # an explicit new key replaces any key file reference
    if values['api_key_file'] and values['api_key']:
        values['api_key'] = ''
    return validate_api_config(values, base_dir=path.resolve().parent)


def _show_info(args):
    if args.list_providers:
        return {'providers': [dict(id=key, **value) for key, value in PROVIDERS.items()],
                'aliases': PROVIDER_ALIASES}
    if args.list_profiles:
        from . import profiles
        return {'profiles': [{key: item[key] for key in ('id', 'name', 'provider', 'model', 'api_format',
                                                         'base_url', 'key_present')}
                             for item in profiles.list_profiles()],
                'usage': '--profile NAME_OR_ID; --role-model ROLE=NAME_OR_ID'}
    from .workflow import list_agent_kinds, load_workflow
    from .model_plan import roles_for
    if args.list_agents:
        return {'fixed_agents': ['maxillary_identifier', 'maxillary_mask_reviewer'],
                'refinement_agent_kinds': list_agent_kinds(),
                'default_refinement_agents': [agent.id for agent in load_workflow().enabled_agents]}
    workflow = load_workflow(args.workflow)
    return dict(workflow.as_dict(), model_roles=[dict(role=role.id, label=role.label, kind=role.kind)
                                                 for role in roles_for(workflow)])


def _default_output():
    return PROJECT_ROOT / 'results' / datetime.now(timezone.utc).strftime('CLI_%Y%m%d_%H%M%S_%f')


def _startup_error(output, error_type, message, secrets):
    """Persist pre-engine failures without credentials, argv or replacing a run trace."""
    try:
        logs = Path(output) / 'logs'
        if (logs / 'run.json').exists():
            return
        logs.mkdir(parents=True, exist_ok=True)
        path = logs / 'startup_error.json'
        if path.exists():
            path = logs / datetime.now(timezone.utc).strftime('startup_error_%Y%m%d_%H%M%S_%f.json')
        value = {'schema_version': 1, 'status': 'failed', 'stage': 'cli_startup',
                 'created_utc': datetime.now(timezone.utc).isoformat(),
                 'error': {'type': error_type, 'message': _redact(message, secrets)}}
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    except (OSError, ValueError):
        # Keep the original exit reason, but never silently claim logs exist.
        sys.stderr.write('Could not write startup JSON log; check output directory permissions.\n')


def main(argv=None):
    from . import oplog
    import sys as _sys
    oplog.log('command_line', program='cli', arguments=list(argv if argv is not None else _sys.argv[1:]))
    parser = build_parser(argv)
    secrets = list(parser.secrets)
    raw_args = list(sys.argv[1:] if argv is None else argv)
    output = str(_default_output())
    for index, value in enumerate(raw_args):
        if value == '--out' and index + 1 < len(raw_args):
            output = raw_args[index + 1]
        elif value.startswith('--out='):
            output = value.partition('=')[2]
    try:
        args = parser.parse_args(raw_args)
    except SystemExit as error:
        if error.code:
            _startup_error(output, 'ArgumentError', 'Command-line arguments are invalid; see --help.', secrets)
        raise
    if args.list_providers or args.list_profiles or args.list_agents or args.show_workflow:
        try:
            print(json.dumps(_show_info(args), ensure_ascii=False, indent=2))
        except Exception:
            parser.exit(1, 'Cannot read workflow configuration. Check the workflow JSON and referenced files.\n')
        return 0
    if not args.ct:
        _startup_error(output, 'ArgumentError', '--ct is required for segmentation.', secrets)
        parser.error('--ct is required for segmentation; use --list-providers, --list-agents or --show-workflow for inspection.')
    try:
        api_config = resolve_api_config(args) if args.mode == 'vlm' else None
        if api_config:
            secrets.append(api_config.api_key)
        if args.role_model and args.mode != 'vlm':
            raise ValueError('--role-model only applies to --mode vlm.')
        role_models = parse_role_models(args.role_model, args.workflow) if args.mode == 'vlm' else {}
    except (ValueError, OSError) as error:
        message = _redact(f'Configuration error: {error}', secrets)
        _startup_error(output, type(error).__name__, message, secrets)
        parser.exit(1, message + '\n')
    except (EOFError, KeyboardInterrupt):
        _startup_error(output, 'KeyEntryCancelled', 'API key entry cancelled.', secrets)
        parser.exit(1, 'API key entry cancelled.\n')
    try:
        result = run(args.ct, output, args.mode, args.threshold, args.opening_mm, args.selection,
                     args.allow_upload, args.intensity_offset, args.config,
                     api_config=api_config, workflow_file=args.workflow, role_models=role_models or None,
                     candidate_method=args.candidate_method, doctor_id=args.doctor_id,user_instruction=args.instruction)
        if isinstance(result,dict):
            result=dict(result,output=str(Path(output).resolve()))
            from .llm_report import refresh_quietly
            if refresh_quietly(output,args.doctor_id) is not None:
                result['llm_report']=str(Path(output).resolve()/'report_for_llm.md')
        print(json.dumps(_redact(result, secrets), ensure_ascii=False, indent=2))
    except KeyboardInterrupt:
        _startup_error(output, 'KeyboardInterrupt', 'Run interrupted before processing records were created.', secrets)
        parser.exit(130, 'Run interrupted. Processing records remain in the output directory.\n')
    except Exception as error:
        message = _redact(f'Run failed ({type(error).__name__}). Output directory: {Path(output).resolve()}. Check its redacted JSON logs.',secrets)
        _startup_error(output, type(error).__name__, message, secrets)
        parser.exit(1, message + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
