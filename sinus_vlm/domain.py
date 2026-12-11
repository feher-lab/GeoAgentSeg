"""Validated inputs and in-memory case data for the segmentation application."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal
import math

from .core import Volume


RunMode = Literal['prepare', 'manual', 'vlm']
ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class RunOptions:
    """One reproducible run; credentials belong to APIConfig, never these inputs."""

    ct: Path
    output: Path
    mode: RunMode = 'vlm'
    threshold: float = -300
    opening_mm: float = 3.0
    selection_file: Path | None = None
    allow_upload: bool = False
    intensity_offset: float = 0
    config_file: Path | None = None
    workflow_file: Path | None = None
    # Per-agent model overrides: ((role_id, config_path), ...). Paths only, no keys.
    role_models: tuple[tuple[str, Path], ...] = ()
    candidate_method: str = 'watershed'
    doctor_id: str | None = None
    user_instruction: str = ''

    def __post_init__(self):
        object.__setattr__(self, 'ct', Path(self.ct).resolve())
        object.__setattr__(self, 'output', Path(self.output).resolve())
        for name in ('selection_file', 'config_file', 'workflow_file'):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, Path(getattr(self, name)).resolve())
        from .model_plan import normalize_overrides
        object.__setattr__(self, 'role_models', tuple(sorted(
            (role, Path(path)) for role, path in normalize_overrides(self.role_models).items())))
        if self.mode not in ('prepare', 'manual', 'vlm'):
            raise ValueError('Invalid mode.')
        if not isinstance(self.user_instruction, str) or len(self.user_instruction) > 4000:
            raise ValueError('文字指令最多 4000 字。')
        if self.doctor_id is not None:
            from .physician_memory import validate_doctor_id
            validate_doctor_id(self.doctor_id)
        if self.candidate_method not in ('watershed', 'opening'):
            raise ValueError('candidate_method must be watershed or opening.')
        if (not _finite_number(self.threshold) or not -1000 < self.threshold < 0
                or not _finite_number(self.opening_mm) or not 0 <= self.opening_mm <= 3):
            raise ValueError('threshold must be in (-1000,0); opening_mm in [0,3].')
        if not _finite_number(self.intensity_offset):
            raise ValueError('Intensity offset must be finite.')
        if self.mode == 'vlm' and not self.allow_upload:
            raise ValueError('VLM sends candidate images to the configured server; pass --allow-upload explicitly.')
        if self.mode == 'manual' and not self.selection_file:
            raise ValueError('--selection is required for manual mode.')


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass
class PreparedCase:
    """Large CT arrays stay in the worker and are never copied into UI state."""

    options: RunOptions
    volume: Volume = field(repr=False)
    components: Any = field(repr=False)
    candidates: list[dict[str, Any]]
    image_paths: list[Path]
    input_quality: dict = field(default_factory=dict, repr=False)
    workflow: Any = field(default=None, repr=False)
    agent_configs: dict = field(default_factory=dict, repr=False)
    models: Any = field(default=None, repr=False)
    doctor_memory: dict = field(default_factory=dict, repr=False)
    # Axial/coronal/sagittal candidate sheets; sent only after a coronal reading is uncertain.
    supplementary_image_paths: list = field(default_factory=list, repr=False)


@dataclass
class CaseSelection:
    selections: list[dict[str, Any]]
    provenance: dict[str, Any] = field(default_factory=dict, repr=False)
