"""Single source of truth for "which commercial model does each agent role use".

A model plan is secret-free: it only references local API JSON files. Saved GUI
profiles (``config/profiles/<uuid>.json``) are such files, as are the legacy
``config/api.local.json`` and any CMD ``--config`` file. Resolution loads every
credential once, before CT processing or a paid request, and freezes the result
in :class:`ResolvedModels`. The UI, background jobs, batch runs, readiness checks
and the segmentation engine all call :func:`resolve_models`; none of them
re-implements the precedence rules.

Precedence for each role (first match wins):

1. explicit per-role override (GUI per-agent selector, CMD ``--role-model``)
2. a refinement agent's ``model_profile`` in the workflow JSON
3. the default model (GUI default selection, CMD ``--profile``/``--config``/flags)

This module never performs network I/O.
"""
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

IDENTIFIER = 'identifier'
LOBE_REVIEW = 'lobe_review'
ANATOMY_REVIEW = 'anatomy_review'
FIXED_ROLES = (IDENTIFIER, LOBE_REVIEW, ANATOMY_REVIEW)
# Roles that call the API only when needed (not counted in expected calls).
CONDITIONAL_ROLES = (LOBE_REVIEW,)

_KIND_LABELS = {
    'identifier': '上颌窦识别 agent',
    'lobe_review': '小叶复核 agent（仅在有不确定小叶时调用）',
    'boundary': '局部边界 agent',
    'coordinator': '连续切片统筹 agent',
    'custom': '自定义 agent',
    'anatomy_review': '最终解剖复核 agent',
}
_SOURCE_LABELS = {'default': '默认模型', 'workflow': '工作流 JSON 指定', 'override': '单独指定'}


@dataclass(frozen=True)
class Role:
    """One commercial API call site in the workflow, in execution order."""

    id: str
    label: str
    kind: str
    workflow_profile: Path | None = None

    @property
    def fixed(self):
        return self.id in FIXED_ROLES

    @property
    def conditional(self):
        return self.id in CONDITIONAL_ROLES


def roles_for(workflow):
    """Identifier, every enabled refinement agent, then the final anatomy reviewer."""
    roles = [Role(IDENTIFIER, _KIND_LABELS['identifier'], 'identifier'),
             Role(LOBE_REVIEW, _KIND_LABELS['lobe_review'], 'lobe_review')]
    for spec in workflow.enabled_agents:
        base = _KIND_LABELS.get(spec.kind, f'{spec.kind} agent')
        label = base if spec.id == spec.kind else f'{base} · {spec.id}'
        roles.append(Role(spec.id, label, spec.kind, spec.model_profile))
    roles.append(Role(ANATOMY_REVIEW, _KIND_LABELS['anatomy_review'], 'anatomy_review'))
    return tuple(roles)


def normalize_overrides(value):
    """Return ``{role_id: absolute config path}`` from a mapping, pairs or None.

    Empty values mean "inherit" and are dropped, so a UI can always submit its
    full selector state. Paths are resolved but not read here.
    """
    if value is None:
        return {}
    shape_error = ValueError('单独指定的模型必须是 {角色: 配置文件} 形式。')
    if isinstance(value, Mapping):
        items = list(value.items())
    elif isinstance(value, (str, bytes)):
        raise shape_error
    else:
        try:
            items = [tuple(pair) for pair in value]
        except TypeError:
            raise shape_error from None
    result = {}
    for pair in items:
        if len(pair) != 2:
            raise shape_error
        role, path = pair
        if not isinstance(role, str) or not role:
            raise ValueError('Agent 角色 ID 必须是非空文本。')
        if path is None or (isinstance(path, str) and not path.strip()):
            continue
        if not isinstance(path, (str, Path)):
            raise ValueError('单独指定的模型配置必须是本地 JSON 文件路径。')
        if role in result:
            raise ValueError(f'Agent 角色 {role} 重复指定了模型。')
        result[role] = str(Path(path).resolve())
    return result


def validate_overrides(overrides, workflow):
    known = {role.id for role in roles_for(workflow)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValueError('以下 agent 角色不在当前启用的工作流中：' + '、'.join(unknown)
                         + '。可用角色：' + '、'.join(sorted(known)))


def _describe(config):
    """Secret-free identity of an API configuration (no key, no key hash)."""
    return dict(provider=getattr(config, 'provider', 'custom'), model=getattr(config, 'model', None),
                api_format=getattr(config, 'api_format', 'chat-completions'),
                base_url=getattr(config, 'base_url', None))


def _material(config):
    return asdict(config) if is_dataclass(config) else dict(vars(config))


@dataclass(frozen=True)
class ResolvedModels:
    """Frozen per-role API configurations for one run. Never serialize directly."""

    default: object
    configs: Mapping[str, object]
    sources: Mapping[str, str]
    roles: tuple[Role, ...]

    def __post_init__(self):
        object.__setattr__(self, 'configs', MappingProxyType(dict(self.configs)))
        object.__setattr__(self, 'sources', MappingProxyType(dict(self.sources)))

    def for_role(self, role_id):
        return self.configs.get(role_id, self.default)

    @property
    def secrets(self):
        keys = [getattr(self.default, 'api_key', '')]
        keys += [getattr(config, 'api_key', '') for config in self.configs.values()]
        return tuple(dict.fromkeys(key for key in keys if key))

    def refinement_configs(self):
        """Configs keyed by workflow agent id, as consumed by refinement_agents."""
        return {role.id: self.configs[role.id] for role in self.roles if not role.fixed}

    def summary(self):
        """Secret-free table of role -> provider/model, for UI, logs and reports."""
        rows = []
        for role in self.roles:
            source = self.sources[role.id]
            rows.append(dict(role=role.id, label=role.label, kind=role.kind, source=source,
                             conditional=role.conditional,
                             source_label=_SOURCE_LABELS[source], **_describe(self.configs[role.id])))
        return rows

    def metadata(self):
        """Job/journal metadata: default model plus every role's model."""
        return dict(_describe(self.default), protocol=getattr(self.default, 'api_format', 'chat-completions'),
                    roles=self.summary())

    def fingerprint_material(self):
        """Includes credentials; only ever hashed, never written."""
        return dict(primary=_material(self.default),
                    roles={role: _material(config) for role, config in self.configs.items()})

    @property
    def expected_api_calls(self):
        """Calls in every full run; conditional roles may add one more."""
        return sum(not role.conditional for role in self.roles)


def resolve_models(workflow, *, default_config=None, config_file=None, overrides=None):
    """Load and freeze each role's APIConfig without any network request.

    ``default_config`` (an already validated in-memory APIConfig, e.g. from CMD
    flags) takes priority over ``config_file``. Raises ValueError for an unknown
    role or an unreadable/invalid local configuration file.
    """
    from . import config as api_config  # module attribute: honours test monkeypatches

    if default_config is None:
        default_config = api_config.load_api_config(config_file)
    overrides = normalize_overrides(overrides)
    validate_overrides(overrides, workflow)
    roles = roles_for(workflow)
    configs, sources, cache = {}, {}, {}

    def load(path):
        key = str(path)
        if key not in cache:
            try:
                cache[key] = api_config.load_api_config(path)
            except ValueError as error:
                raise ValueError(f'无法读取模型配置 {Path(path).name}：{error}') from None
        return cache[key]

    for role in roles:
        if role.id in overrides:
            configs[role.id], sources[role.id] = load(overrides[role.id]), 'override'
        elif role.workflow_profile is not None:
            configs[role.id], sources[role.id] = load(role.workflow_profile), 'workflow'
        else:
            configs[role.id], sources[role.id] = default_config, 'default'
    return ResolvedModels(default_config, configs, sources, roles)


def describe_plan(summary):
    """One-line human summary grouped by model, e.g. for readiness checks."""
    from .providers import PROVIDERS
    groups = {}
    for row in summary:
        provider = PROVIDERS.get(row['provider'], {}).get('label', row['provider'])
        groups.setdefault((provider, row['model']), []).append(row['label'])
    if len(groups) == 1:
        (provider, model), labels = next(iter(groups.items()))
        return f'全部 {len(labels)} 个 agent 使用 {provider} / {model}'
    return '；'.join(f'{provider} / {model}：' + '、'.join(labels) for (provider, model), labels in groups.items())
