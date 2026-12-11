"""Deterministic tools used by the agents: geometry, region→slice mapping, evidence.

Edits act on whole slices of ONE plane (coronal y or axial z), so every anatomical
word has to become a slice range: anterior/posterior → coronal y; superior/inferior
(roof, orbital floor, alveolar recess) → axial z; medial/lateral wall and ostium are
in-plane directions, so they keep the full coronal extent and the operation itself
(e.g. tighten) acts on that wall. The vision agent may then narrow the range.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LABELS = {'left': 1, 'right': 2}
# Default 3D camera looks at the face from the front: screen-left = patient RIGHT.
SCREEN_TO_PATIENT = {'left': 'right', 'right': 'left'}
REGION_RULES = {
    'whole': ('coronal', 0, 1), 'medial_wall': ('coronal', 0, 1), 'lateral_wall': ('coronal', 0, 1),
    'ostium': ('coronal', .25, .75), 'zygomatic_recess': ('coronal', .3, .9),
    'anterior': ('coronal', 2 / 3, 1), 'middle': ('coronal', 1 / 3, 2 / 3), 'posterior': ('coronal', 0, 1 / 3),
    'superior': ('axial', 2 / 3, 1), 'orbital_floor': ('axial', .75, 1),
    'inferior': ('axial', 0, 1 / 3), 'alveolar_recess': ('axial', 0, .3),
}
REGION_WORDS = {'whole': 'the whole sinus', 'anterior': 'the anterior part', 'middle': 'the middle part',
                'posterior': 'the posterior part', 'superior': 'the upper part (roof)', 'inferior': 'the lower part (floor)',
                'medial_wall': 'the medial wall', 'lateral_wall': 'the lateral wall', 'ostium': 'the ostium region',
                'alveolar_recess': 'the alveolar recess', 'zygomatic_recess': 'the zygomatic recess',
                'orbital_floor': 'the orbital floor (roof of the sinus)'}
AXIS = {'coronal': 1, 'axial': 2}


def patient_side(side, reference):
    if side in ('left', 'right') and reference == 'screen':
        return SCREEN_TO_PATIENT[side]
    return side


def geometry(mask):
    """Per side: coronal y and axial z extents of the current mask."""
    output = {}
    for side, label in LABELS.items():
        coords = np.argwhere(mask == label)
        if len(coords):
            output[side] = dict(coronal=[int(coords[:, 1].min()), int(coords[:, 1].max())],
                                axial=[int(coords[:, 2].min()), int(coords[:, 2].max())])
    return output


def candidate_range(location, side, geo, shape):
    """Slice range proposed by the region words (before visual grounding)."""
    if location.slice_numbers:
        plane = location.slice_plane if location.slice_plane in AXIS else 'coronal'
        low, high = min(location.slice_numbers), max(location.slice_numbers)
        low, high = max(0, low), min(shape[AXIS[plane]] - 1, high)
        return dict(plane=plane, start=low, end=high, source='explicit slice numbers',
                    description=f'{plane} slices {low}–{high} as stated')
    planes = {REGION_RULES[r][0] for r in location.regions}
    plane = 'coronal' if 'coronal' in planes and len(planes) > 1 else planes.pop()
    regions = [r for r in location.regions if REGION_RULES[r][0] == plane]
    low, high = geo[side][plane]
    span = high - low
    start = min(low + int(round(REGION_RULES[r][1] * span)) for r in regions)
    end = max(low + int(round(REGION_RULES[r][2] * span)) for r in regions)
    words = ', '.join(REGION_WORDS[r] for r in regions)
    return dict(plane=plane, start=int(start), end=int(max(start, end)), source='region rule',
                description=f'{words} of the {side} sinus → {plane} slices {start}–{end} (sinus spans {low}–{high})')


def range_has_mask(mask, side, plane, start, end):
    window = [slice(None)] * 3
    window[AXIS[plane]] = slice(start, end + 1)
    return bool(np.any(mask[tuple(window)] == LABELS[side]))


def grounding_pages(volume, mask, side, candidate, directory):
    """Coronal evidence (5 positions across the sinus + the candidate ends) for one side."""
    from ..refinement_agents import _bounds, _roi_image
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    label = LABELS[side]
    coords = np.argwhere(mask == label)
    low, high = _bounds(mask, volume.spacing, label, padding_mm=5)
    ys = {int(np.percentile(coords[:, 1], q)) for q in (10, 30, 50, 70, 90)}
    if candidate['plane'] == 'coronal':
        ys |= {candidate['start'], candidate['end']}
    ys = sorted(ys)
    z_low, z_high = int(low[2]), int(high[2]) - 1
    canvas = Image.new('RGB', (256 * len(ys), 40 + 2 * 250), (15, 22, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), f'PATIENT {side.upper()} | CORONAL posterior->anterior | row1 CT, row2 current mask | '
                      f'vertical axis: z={z_low} (bottom) .. z={z_high} (top)', fill='white')
    for column, y in enumerate(ys):
        mark = ' *' if candidate['plane'] == 'coronal' and candidate['start'] <= y <= candidate['end'] else ''
        draw.text((column * 256 + 6, 22), f'y={y}{mark}', fill='white')
        for row, labels in enumerate((None, mask)):
            canvas.paste(_roi_image(volume, labels, 1, y, low, high, (256, 240)), (column * 256, 40 + row * 250))
    path = directory / f'{side}_grounding_coronal.png'
    canvas.save(path)
    return [path], ys
