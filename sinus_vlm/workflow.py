"""Local, declarative refinement workflows with fixed anatomy safety gates.

JSON can add task prompts and select existing agent kinds. It cannot import Python,
execute code, change voxel safety limits, bypass identification/final review, or
read credentials into an audit snapshot. Trusted Python extensions may register a
factory whose instance implements ``run(case, mask, anchor, config)``; the workflow
runner configures its ``spec`` attribute (or calls ``configure(spec)``).
"""
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import RLock
from typing import Callable


MAX_REFINEMENT_AGENTS = 16
MAX_PROMPT_BYTES = 128 * 1024
_IDENTIFIER = re.compile(r'[a-z][a-z0-9_-]{0,63}\Z')
_WINDOWS_DEVICES = {'con','prn','aux','nul'} | {f'{prefix}{n}' for prefix in ('com','lpt') for n in range(1,10)}

# These are descriptions for audit/reproducibility, never configurable settings.
FIXED_CONSTRAINTS = {
    'target': 'maxillary_sinus_aerated_air_space',
    'max_shell_mm': 1.0,
    'protected_core_mm': 1.0,
    'max_changed_fraction_per_side': 0.12,
    'arbitrary_voxel_output': False,
    'new_sides_or_unanchored_islands': False,
    'final_anatomy_review_required': True,
}


def _boundary_factory():
    from .refinement_agents import LocalBoundaryAgent
    return LocalBoundaryAgent()


def _coordinator_factory():
    from .refinement_agents import ContinuousSliceCoordinatorAgent
    return ContinuousSliceCoordinatorAgent()


def _custom_factory():
    from .refinement_agents import CustomRefinementAgent
    return CustomRefinementAgent()


@dataclass(frozen=True)
class _Registration:
    factory: Callable
    evidence_kind: str
    builtin: bool = False


_REGISTRY = {
    'boundary': _Registration(_boundary_factory, 'boundary', True),
    'coordinator': _Registration(_coordinator_factory, 'coordinator', True),
    'custom': _Registration(_custom_factory, 'boundary', True),
}
_REGISTRY_LOCK = RLock()


def register_agent_kind(kind, factory, *, evidence_kind='boundary'):
    """Register trusted application code; JSON never invokes dynamic imports.

    ``factory()`` returns an agent with ``run(case, mask, anchor, config)``. Its
    response must use the same bounded refinement JSON contract as built-in roles.
    The caller applies and validates edits independently of this factory. Built-in
    registrations and duplicate names cannot be replaced.
    """
    if not isinstance(kind, str) or not _IDENTIFIER.fullmatch(kind):
        raise ValueError('Agent kind must be a lowercase identifier (up to 64 characters).')
    if not callable(factory):
        raise ValueError('Agent factory must be callable.')
    if evidence_kind not in ('boundary', 'coordinator'):
        raise ValueError('Agent evidence_kind must be boundary or coordinator.')
    with _REGISTRY_LOCK:
        if kind in _REGISTRY:
            raise ValueError('Agent kind is already registered; replacements are not allowed.')
        _REGISTRY[kind] = _Registration(factory, evidence_kind)


def list_agent_kinds():
    """Return registered kind names in stable registration order."""
    with _REGISTRY_LOCK:
        return list(_REGISTRY)


def get_factory(kind):
    with _REGISTRY_LOCK:
        registration = _REGISTRY.get(kind)
    if registration is None:
        raise ValueError('Unknown agent kind. Register trusted Python factories before loading the workflow.')
    return registration.factory


def get_evidence_kind(kind):
    with _REGISTRY_LOCK:
        registration = _REGISTRY.get(kind)
    if registration is None:
        raise ValueError('Unknown agent kind.')
    return registration.evidence_kind


@dataclass(frozen=True)
class AgentSpec:
    id: str
    kind: str
    enabled: bool = True
    prompt_file: Path | None = None
    model_profile: Path | None = None
    evidence: str | None = None
    _prompt_text: str = field(default='', repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.id, str) or not _IDENTIFIER.fullmatch(self.id):
            raise ValueError('Agent id must be a lowercase identifier (up to 64 characters).')
        if self.id in _WINDOWS_DEVICES or self.id in ('coarse', 'coarse_mask', 'proposals', 'final', 'identifier', 'anatomy_review'):
            raise ValueError('Agent id is reserved for a mandatory workflow artifact or gate.')
        if not isinstance(self.kind, str) or self.kind not in list_agent_kinds():
            raise ValueError('Unknown agent kind.')
        if type(self.enabled) is not bool:
            raise ValueError('Agent enabled must be true or false.')
        for name in ('prompt_file', 'model_profile'):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value))
        if not isinstance(self._prompt_text, str):
            raise ValueError('Agent prompt must be plain text.')
        if self.evidence is not None:
            if self.kind != 'custom' or self.evidence not in ('boundary', 'coordinator'):
                raise ValueError('Only custom agents can select evidence: boundary or coordinator.')

    def read_prompt(self):
        """Return the immutable prompt loaded before execution, never execute it."""
        return self._prompt_text

    @property
    def prompt_sha256(self):
        return sha256(self._prompt_text.encode('utf-8')).hexdigest() if self._prompt_text else None

    @property
    def evidence_kind(self):
        return self.evidence or get_evidence_kind(self.kind)

    def as_dict(self):
        """Audit metadata only: APIConfig and credentials are deliberately absent."""
        return dict(id=self.id, kind=self.kind, enabled=self.enabled,
                    evidence=self.evidence, evidence_kind=self.evidence_kind,
                    prompt_file=str(self.prompt_file) if self.prompt_file else None,
                    prompt_text=self._prompt_text or None, prompt_sha256=self.prompt_sha256,
                    model_profile=str(self.model_profile) if self.model_profile else None)

    to_dict = as_dict


@dataclass(frozen=True)
class WorkflowSpec:
    agents: tuple[AgentSpec, ...]
    version: int = 1
    source: Path | None = None

    def __post_init__(self):
        object.__setattr__(self, 'agents', tuple(self.agents))
        if self.source is not None:
            object.__setattr__(self, 'source', Path(self.source))
        if type(self.version) is not int or self.version != 1:
            raise ValueError('Only workflow version 1 is supported.')
        if not 2 <= len(self.agents) <= MAX_REFINEMENT_AGENTS:
            raise ValueError(f'Workflow must define 2 to {MAX_REFINEMENT_AGENTS} refinement agents.')
        if not all(isinstance(agent, AgentSpec) for agent in self.agents):
            raise ValueError('Workflow agents must be AgentSpec values.')
        if len({agent.id for agent in self.agents}) != len(self.agents):
            raise ValueError('Agent ids must be unique, including disabled agents.')
        enabled = self.enabled_agents
        if not enabled or enabled[0].kind != 'boundary':
            raise ValueError('The first enabled refinement agent must be boundary.')
        if enabled[-1].kind != 'coordinator':
            raise ValueError('The last enabled refinement agent must be coordinator.')
        # A single final coordinator receives the entire consecutive sequence.
        # Additional specialist roles may operate only before that last optimizer.
        if any(agent.kind == 'coordinator' for agent in enabled[:-1]):
            raise ValueError('Only the final enabled refinement agent may be coordinator.')

    @property
    def enabled_agents(self):
        return tuple(agent for agent in self.agents if agent.enabled)

    @property
    def expected_api_calls(self):
        """Identifier + enabled refiners + mandatory final anatomy review."""
        return len(self.enabled_agents) + 2

    def as_dict(self):
        return dict(version=self.version, source=str(self.source) if self.source else None,
                    refinement_agents=[agent.as_dict() for agent in self.agents],
                    mandatory_before=['maxillary_identifier'],
                    mandatory_after=['maxillary_anatomy_reviewer'],
                    fixed_constraints=dict(FIXED_CONSTRAINTS),
                    expected_api_calls=self.expected_api_calls)

    to_dict = as_dict


def default_workflow():
    return WorkflowSpec((AgentSpec('boundary', 'boundary'), AgentSpec('coordinator', 'coordinator')))


def _relative_path(value, base, name):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or '\x00' in value or len(value) > 4096:
        raise ValueError(f'Agent {name} must be a nonempty local file path.')
    if '://' in value:
        raise ValueError(f'Agent {name} must be a local file path, not a URL.')
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def _load_prompt(path):
    try:
        if path.stat().st_size > MAX_PROMPT_BYTES:
            raise ValueError('Agent prompt exceeds the 128 KiB limit.')
        text = path.read_text(encoding='utf-8-sig')
    except (OSError, UnicodeError):
        raise ValueError('Cannot read agent prompt. Use an existing local UTF-8 text file.') from None
    if not text.strip() or '\x00' in text:
        raise ValueError('Agent prompt must contain nonempty plain text without null bytes.')
    if len(text.encode('utf-8')) > MAX_PROMPT_BYTES:
        raise ValueError('Agent prompt exceeds the 128 KiB limit.')
    return text


def load_workflow(path=None):
    """Validate a JSON v1 workflow and snapshot local prompt text before API use."""
    if path is None:
        return default_workflow()
    path = Path(path).resolve()
    try:
        if path.stat().st_size > 256 * 1024:
            raise ValueError('Workflow JSON exceeds the 256 KiB limit.')
        value = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ValueError('Cannot read workflow. Use an existing local UTF-8 JSON file.') from None
    if not isinstance(value, dict) or set(value) != {'version', 'refinement_agents'}:
        raise ValueError('Workflow fields must be exactly version and refinement_agents; safety gates are fixed.')
    if type(value['version']) is not int or value['version'] != 1:
        raise ValueError('Only workflow version 1 is supported.')
    entries = value['refinement_agents']
    if not isinstance(entries, list) or not 2 <= len(entries) <= MAX_REFINEMENT_AGENTS:
        raise ValueError(f'Workflow must define 2 to {MAX_REFINEMENT_AGENTS} refinement agents.')
    agents = []
    for item in entries:
        allowed = {'id', 'kind', 'enabled', 'prompt_file', 'model_profile', 'evidence'}
        if not isinstance(item, dict) or not {'id', 'kind'} <= set(item) or set(item) - allowed:
            raise ValueError('Agent fields may only be id, kind, enabled, prompt_file, model_profile and evidence.')
        prompt_file = _relative_path(item.get('prompt_file'), path.parent, 'prompt_file')
        model_profile = _relative_path(item.get('model_profile'), path.parent, 'model_profile')
        prompt_text = _load_prompt(prompt_file) if prompt_file else ''
        spec = AgentSpec(item['id'], item['kind'], item.get('enabled', True),
                         prompt_file, model_profile, item.get('evidence'), prompt_text)
        if spec.kind == 'custom' and spec.enabled and not prompt_text:
            raise ValueError('An enabled custom agent requires a nonempty prompt_file.')
        agents.append(spec)
    return WorkflowSpec(tuple(agents), value['version'], path)


def resolve_model(spec, default_config):
    """Resolve a role-specific local profile without putting secrets in metadata."""
    if not isinstance(spec, AgentSpec):
        raise ValueError('Model resolution requires an AgentSpec.')
    if spec.model_profile is None:
        return default_config
    from .config import load_api_config
    return load_api_config(spec.model_profile)
