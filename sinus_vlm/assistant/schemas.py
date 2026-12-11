"""Typed outputs of every agent (validated with Pydantic before use)."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ..physician_memory import CONTEXTS

Side = Literal['left', 'right', 'both', 'unspecified']
Region = Literal['whole', 'anterior', 'middle', 'posterior', 'superior', 'inferior', 'medial_wall', 'lateral_wall',
                 'ostium', 'alveolar_recess', 'zygomatic_recess', 'orbital_floor']
Operation = Literal['tighten', 'expand', 'smooth', 'fit_bone_edge', 'keep']
OPTION_FOR = {'tighten': 'tight', 'expand': 'relaxed', 'smooth': 'smooth', 'fit_bone_edge': 'edge', 'keep': 'keep'}


class Intent(BaseModel):
    intent: Literal['segment', 'adjust', 'question', 'confirm', 'discard', 'undo', 'other']
    language: Literal['en', 'zh', 'other'] = 'en'
    reason: str = ''


class LocationSpec(BaseModel):
    """WHERE the physician wants the change (agent 1 of the instruction pipeline)."""
    side: Side = 'unspecified'
    side_reference: Literal['patient', 'screen', 'unspecified'] = 'unspecified'
    regions: list[Region] = Field(default_factory=lambda: ['whole'])
    slice_numbers: list[int] = Field(default_factory=list)
    slice_plane: Literal['coronal', 'axial', 'unspecified'] = 'unspecified'
    quote: str = ''
    ambiguous: bool = False
    question: str = ''

    @field_validator('regions')
    @classmethod
    def _non_empty(cls, value):
        return value or ['whole']


class ActionSpec(BaseModel):
    """WHAT change the physician wants (agent 2 of the instruction pipeline)."""
    operation: Operation = 'keep'
    magnitude: Literal['slight', 'moderate', 'marked', 'unspecified'] = 'unspecified'
    exclude_structures: list[str] = Field(default_factory=list)
    context: Literal[CONTEXTS] = 'general'
    quote: str = ''
    ambiguous: bool = False
    question: str = ''


class Grounding(BaseModel):
    """Image-grounded slice range (agent 3, vision, coronal-first)."""
    plane: Literal['coronal', 'axial']
    start: int
    end: int
    confidence: float = Field(0.5, ge=0, le=1)
    need_other_planes: bool = False
    rationale: str = ''


class Verification(BaseModel):
    """Independent check that the command matches the request (agent 4)."""
    consistent: bool
    message: str = ''
    question: str = ''
