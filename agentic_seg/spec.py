"""Declarative description of a segmentation task.

Everything that is specific to one anatomical structure lives here: which
intensities the target is made of, which operator enumerates the options, where
the target normally lies (the default when no model is used, and the check on a
model's answer), and how the task is explained to the model. The engine itself
contains no anatomy.

A spec can be written in Python (see ``agentic_seg/tasks``) or as JSON
(:func:`load_task_file`); both give the same frozen dataclasses.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Any, Mapping

OPERATORS = ('basins', 'components')
EXTERIOR_RULES = ('side_contact', 'envelope', 'field_of_view', 'none')
PLANES = {'sagittal': 0, 'coronal': 1, 'axial': 2, 'image': 2}   # 'image': the plane of a 2D picture
MODALITIES = ('CT', 'CBCT', 'MR', 'US', 'XR')
CALIBRATIONS = ('none', 'air_tissue', 'percentile')
TONES = ('auto', 'dark', 'bright', 'mid')
FEATURES = ('volume_ml', 'log_volume', 'x_mm', 'left_mm', 'right_mm', 'lateral_mm', 'ap', 'si',
            'extent_x_mm', 'extent_y_mm', 'extent_z_mm', 'elongation_z', 'mean_hu', 'touches_z', 'touches_edge')


def _number(value, name, low=-math.inf, high=math.inf):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not low <= value <= high:
        raise ValueError(f'{name} must be a finite number in [{low}, {high}].')
    return float(value)


@dataclass(frozen=True)
class Window:
    """Voxels the target is made of: ``low <= intensity < high`` (after calibration).

    Units: Hounsfield units for CT; for ``calibrate='percentile'`` normalised units in which
    the 1st / 99th percentile of the image's non-background values are 0 / 1000.
    """

    low: float = -1200.0
    high: float = -300.0
    # 'none': values are used as stored (plus the loader's automatic +-1000 shift repair).
    # 'air_tissue': two-point rescale so the measured air peak is -1000 and the soft-tissue
    # peak is 0 (CBCT and other scanners without a Hounsfield scale).
    # 'percentile': images without a physical scale (MRI, ultrasound, radiographs).
    calibrate: str = 'none'
    # Whether the target is darker or brighter than what surrounds it (used to trim edge
    # voxels). 'auto' keeps the CT rule: dark when the window lies below 0 HU.
    tone: str = 'auto'

    def __post_init__(self):
        _number(self.low, 'window.low'); _number(self.high, 'window.high')
        if self.low >= self.high:
            raise ValueError('window.low must be below window.high.')
        if self.calibrate not in CALIBRATIONS:
            raise ValueError(f'window.calibrate must be one of {CALIBRATIONS}.')
        if self.tone not in TONES:
            raise ValueError(f'window.tone must be one of {TONES}.')

    @property
    def polarity(self):
        """'dark' = darker than its surroundings (air), 'bright' = denser (bone, stone, contrast),
        'mid' = an intermediate soft tissue (no edge trim)."""
        if self.tone != 'auto':
            return self.tone
        return 'dark' if self.high <= 0 else 'bright'

    def mask(self, data):
        return (data >= self.low) & (data < self.high)


@dataclass(frozen=True)
class Proposer:
    """The operator that enumerates the options (candidates) and its scale."""

    operator: str = 'basins'
    grid_mm: float = 1.0             # working resolution of the enumeration
    core_mm: float = 4.0             # basins: a core is target material at least this far from any wall
    merge_ratio: float | None = 0.8  # basins: neck >= ratio x depth of the shallower basin -> one cavity
    min_ml: float = 0.3
    max_ml: float = 60.0
    min_extent_mm: float = 4.0
    # how material outside the body is kept out of the option set; 'field_of_view' removes the
    # constant padding around an ultrasound sector or an MRI field (images without a body outline)
    exterior: str = 'side_contact'
    max_side_contact_mm2: float = 100.0
    envelope_close_mm: float = 4.0
    envelope_tissue_hu: float = -300.0
    max_candidates: int = 24
    edge_trim_hu: float | None = None   # partial-volume trim of the final mask surface
    # Two-level options: every region of at least split_min_ml is also offered cut into finer
    # parts (basins with split_core_mm, no merging, optionally inside the stricter split_window).
    # A region and its parts are alternatives; the selection (rules, model or oracle) decides
    # whether to take the whole region or some of its parts. Regions above max_ml are then not
    # offered whole, but their parts are.
    split_min_ml: float | None = None
    split_core_mm: float | None = None
    split_window: tuple | None = None
    split_rest_core_mm: float | None = None   # also cut what the split window left out into basins (no merging)

    def __post_init__(self):
        if self.operator not in OPERATORS:
            raise ValueError(f'proposer.operator must be one of {OPERATORS}.')
        if self.exterior not in EXTERIOR_RULES:
            raise ValueError(f'proposer.exterior must be one of {EXTERIOR_RULES}.')
        _number(self.grid_mm, 'proposer.grid_mm', 0.1, 10)
        _number(self.core_mm, 'proposer.core_mm', 0.1, 50)
        if self.split_min_ml is not None:
            _number(self.split_min_ml, 'proposer.split_min_ml', 0)
        if self.split_core_mm is not None:
            _number(self.split_core_mm, 'proposer.split_core_mm', 0.1, 50)
        if self.split_rest_core_mm is not None:
            _number(self.split_rest_core_mm, 'proposer.split_rest_core_mm', 0.1, 50)
        if self.split_window is not None:
            if len(self.split_window) != 2 or not self.split_window[0] < self.split_window[1]:
                raise ValueError('proposer.split_window must be [low, high] with low < high.')
            object.__setattr__(self, 'split_window', (float(self.split_window[0]), float(self.split_window[1])))
        if self.merge_ratio is not None:
            _number(self.merge_ratio, 'proposer.merge_ratio', 0, 1)
        _number(self.min_ml, 'proposer.min_ml', 0); _number(self.max_ml, 'proposer.max_ml', 0)
        if self.min_ml >= self.max_ml:
            raise ValueError('proposer.min_ml must be below proposer.max_ml.')
        if not isinstance(self.max_candidates, int) or not 1 <= self.max_candidates <= 60:
            raise ValueError('proposer.max_candidates must be an integer in [1, 60].')


@dataclass(frozen=True)
class Prior:
    """Where a target normally lies, in a frame derived from the body in the scan.

    ``gates``  feature -> (low, high); ``None`` leaves one end open. A candidate outside
               a gate is never the default and a model's choice outside it is replaced.
    ``score``  feature -> weight; the default is the gated candidate with the highest
               weighted sum.
    ``mirror_of`` names the contralateral target: a pair must be mirror images across
               the midline within ``max_mirror_mm``.
    ``veto``   gates applied to a MODEL's choice only: a choice outside them is replaced
               by the default (e.g. a 'left' structure chosen on the patient's right).
    Features: see ``agentic_seg.priors.candidate_features``.
    """

    gates: Mapping[str, tuple] = field(default_factory=dict)
    veto: Mapping[str, tuple] = field(default_factory=dict)
    score: Mapping[str, float] = field(default_factory=lambda: {'log_volume': 1.0})
    mirror_of: str | None = None
    max_mirror_mm: float = 20.0
    min_mirror_volume_ratio: float = 0.05

    def __post_init__(self):
        for attribute in ('gates', 'veto'):
            gates = {}
            for name, bounds in dict(getattr(self, attribute)).items():
                if name not in FEATURES:
                    raise ValueError(f'Unknown prior feature {name!r}. Known: {FEATURES}.')
                if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                    raise ValueError(f'Gate {name!r} must be [low, high]; use null for an open end.')
                low, high = (None if b is None else _number(b, f'gate {name}') for b in bounds)
                if low is not None and high is not None and low > high:
                    raise ValueError(f'Gate {name!r}: low is above high.')
                gates[name] = (low, high)
            object.__setattr__(self, attribute, gates)
        score = {}
        for name, weight in dict(self.score).items():
            if name not in FEATURES:
                raise ValueError(f'Unknown prior feature {name!r}. Known: {FEATURES}.')
            score[name] = _number(weight, f'score {name}')
        object.__setattr__(self, 'score', score)


@dataclass(frozen=True)
class Trim:
    """Optional bounded refinement of one target: nested 'remove the thin parts' options.

    Each radius r gives one option: the part of the mask that survives a morphological
    opening of radius r, grown back by ``shell_mm`` inside the mask. Larger r removes
    more (channels narrower than 2r and whatever hangs behind them). The options are
    nested, only remove voxels, and an option that removes more than
    ``max_remove_fraction`` of the mask is not offered.
    """

    radii_mm: tuple = (1.0, 1.5, 2.0, 2.5, 3.0)
    default_index: int | None = 2      # None = keep the untrimmed mask by default
    shell_mm: float = 1.0
    max_remove_fraction: float = 0.35

    def __post_init__(self):
        radii = tuple(_number(r, 'trim radius', 0.2, 30) for r in self.radii_mm)
        if not radii or list(radii) != sorted(set(radii)) or len(radii) > 8:
            raise ValueError('trim.radii_mm must be 1-8 increasing radii.')
        object.__setattr__(self, 'radii_mm', radii)
        if self.default_index is not None and not 0 <= self.default_index < len(radii):
            raise ValueError('trim.default_index is outside radii_mm.')
        _number(self.max_remove_fraction, 'trim.max_remove_fraction', 0, 1)


@dataclass(frozen=True)
class Target:
    name: str
    label: int                       # value written into the output mask
    description: str                 # what the model is asked to find, in plain anatomical terms
    prior: Prior = field(default_factory=Prior)
    max_parts: int = 1               # 1 = exactly one option; >1 = a union of up to this many
    trim: Trim | None = None
    # Dataset-independent name of the structure ('pharynx', 'lung_left', ...). Each dataset
    # description maps these names to its own label values or mask files (datasets.py).
    structure: str | None = None
    gt_label: int | None = None      # fallback: label value when no dataset description applies

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.replace('_', '').isalnum():
            raise ValueError('target.name must be letters, digits and underscores.')
        if not isinstance(self.label, int) or isinstance(self.label, bool) or not 1 <= self.label <= 255:
            raise ValueError('target.label must be an integer in [1, 255].')
        if not isinstance(self.max_parts, int) or not 1 <= self.max_parts <= 12:
            raise ValueError('target.max_parts must be an integer in [1, 12].')


@dataclass(frozen=True)
class TaskSpec:
    name: str
    title: str
    material: str                    # what the candidates are made of, e.g. 'air cavity'
    targets: tuple
    window: Window = field(default_factory=Window)
    proposer: Proposer = field(default_factory=Proposer)
    exclude: tuple = ()              # neighbouring structures that must not be selected
    primary_plane: str = 'coronal'
    view_note: str = ''              # landmarks visible in the primary plane
    display_window: tuple = (-1000.0, 1000.0)
    # A target the model leaves out is filled from the prior when a gated option exists.
    complete_missing: bool = True
    notes: str = ''                  # validation status and known limits; shown by `list`
    modality: str = 'CT'             # what the images are; named in the prompt and used when loading

    def __post_init__(self):
        if self.modality not in MODALITIES:
            raise ValueError(f'modality must be one of {MODALITIES}.')
        targets = tuple(self.targets)
        if not targets:
            raise ValueError('A task needs at least one target.')
        names = [t.name for t in targets]; labels = [t.label for t in targets]
        if len(set(names)) != len(names) or len(set(labels)) != len(labels):
            raise ValueError('Target names and labels must be unique.')
        for target in targets:
            mirror = target.prior.mirror_of
            if mirror is not None and (mirror not in names or mirror == target.name):
                raise ValueError(f'Target {target.name!r}: mirror_of must name another target.')
        if self.primary_plane not in PLANES:
            raise ValueError(f'primary_plane must be one of {tuple(PLANES)}.')
        low, high = (float(v) for v in self.display_window)
        if low >= high:
            raise ValueError('display_window must be [low, high].')
        object.__setattr__(self, 'targets', targets)
        object.__setattr__(self, 'exclude', tuple(str(x) for x in self.exclude))
        object.__setattr__(self, 'display_window', (low, high))

    def target(self, name):
        for target in self.targets:
            if target.name == name:
                return target
        raise KeyError(name)

    def to_dict(self):
        return _plain(self)


def _plain(value):
    if hasattr(value, '__dataclass_fields__'):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _build(cls, data, where):
    if not isinstance(data, Mapping):
        raise ValueError(f'{where} must be a JSON object.')
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f'{where}: unknown field(s) {sorted(unknown)}. Known: {sorted(known)}.')
    return cls(**data)


def task_from_dict(data: Mapping[str, Any]) -> TaskSpec:
    """Build a validated TaskSpec from plain JSON data. Unknown fields are errors."""
    if not isinstance(data, Mapping):
        raise ValueError('A task file must contain one JSON object.')
    data = dict(data)
    targets = []
    for index, item in enumerate(data.get('targets') or ()):
        item = dict(item) if isinstance(item, Mapping) else item
        where = f'targets[{index}]'
        if isinstance(item, Mapping):
            if 'prior' in item:
                item['prior'] = _build(Prior, item['prior'], where + '.prior')
            if item.get('trim') is not None:
                trim = dict(item['trim'])
                if 'radii_mm' in trim:
                    trim['radii_mm'] = tuple(trim['radii_mm'])
                item['trim'] = _build(Trim, trim, where + '.trim')
        targets.append(_build(Target, item, where))
    data['targets'] = tuple(targets)
    if 'window' in data:
        data['window'] = _build(Window, data['window'], 'window')
    if 'proposer' in data:
        data['proposer'] = _build(Proposer, data['proposer'], 'proposer')
    for key in ('exclude', 'display_window'):
        if key in data:
            data[key] = tuple(data[key])
    return _build(TaskSpec, data, 'task')


def load_task_file(path) -> TaskSpec:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        raise ValueError(f'Task file not found: {path}') from None
    except ValueError as error:
        raise ValueError(f'Task file {path.name} is not valid JSON: {error}') from None
    return task_from_dict(data)
