"""Lobe pruning: remove leak lobes attached to a selected maxillary basin.

After identification, each side's mask is one watershed basin. On NasalSeg the
remaining error was almost entirely over-segmentation through the ostium /
infundibulum into ethmoid cells or the nasal airway (superior-medial, attached by
a narrow neck). This stage splits each side into a MAIN lobe (the deepest air
region) and PERIPHERAL lobes using a finer watershed, then:

* ``auto_drop``  small, shallow peripheral lobes (clear leaks) are removed by
  this deterministic tool;
* ``ambiguous``  large or deep lobes (possibly a real alveolar/zygomatic recess)
  are KEPT by default and, in commercial mode, offered to the LobeReviewAgent.

Every action is subtractive: precomputed lobes only, the main lobe is always kept,
and at most ``MAX_REMOVED_FRACTION`` of a side can be removed. No new voxels,
labels or sides can appear. Measured motivation and limits: VALIDATION.md.
"""
from dataclasses import dataclass, field

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

LOBE_CORE_MM = 2.5
AUTO_DROP_MAX_FRACTION = 0.30
AUTO_DROP_MAX_DEPTH_MM = 5.0
MAX_REMOVED_FRACTION = 0.45
SIDE_LABELS = {'left': 1, 'right': 2}


@dataclass
class SideLobes:
    side: str
    box: tuple = field(repr=False)
    labels: np.ndarray = field(repr=False)   # lobe labels inside ``box`` (0 = outside)
    main: int = 0
    lobes: list = field(default_factory=list)  # peripheral lobe descriptors


def _split(mask, spacing):
    from skimage.segmentation import watershed
    dist = ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    markers, count = ndi.label(dist >= LOBE_CORE_MM)
    if count < 2:
        return None, dist
    return watershed(-dist, markers, mask=mask), dist


def _direction(offset, side):
    """Plain-language position of a lobe relative to the main lobe (RAS mm)."""
    words = []
    medial = offset[0] > 0 if side == 'left' else offset[0] < 0  # RAS +x = patient right
    if abs(offset[0]) >= 3:
        words.append('medial' if medial else 'lateral')
    if abs(offset[1]) >= 3:
        words.append('anterior' if offset[1] > 0 else 'posterior')
    if abs(offset[2]) >= 3:
        words.append('superior' if offset[2] > 0 else 'inferior')
    return words or ['adjacent']


def plan_lobes(volume, mask, suspect_sides=()):
    """Describe peripheral lobes per side in the canonical full-resolution grid.

    ``suspect_sides`` are sides whose candidate is known to carry a leak (flagged by
    the identifier or filled by the completion prior): there, an ambiguous lobe lying
    medial to the main lobe defaults to 'drop' (an agent may still keep it).
    """
    plans = {}
    for side, label in SIDE_LABELS.items():
        side_mask = mask == label
        if not side_mask.any():
            continue
        pad = np.ceil(LOBE_CORE_MM * 2 / volume.spacing).astype(int)
        coords = np.argwhere(side_mask)
        lo = np.maximum(coords.min(axis=0) - pad, 0)
        hi = np.minimum(coords.max(axis=0) + pad + 1, mask.shape)
        box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        local = side_mask[box]
        labels, dist = _split(local, volume.spacing)
        if labels is None:
            plans[side] = SideLobes(side, box, local.astype(np.int32), 1, [])
            continue
        main = int(labels[np.unravel_index(np.argmax(np.where(labels > 0, dist, 0)), dist.shape)])
        total = int(local.sum())
        main_mask = labels == main
        main_center = nib.affines.apply_affine(volume.canonical.affine, np.argwhere(main_mask).mean(axis=0) + lo)
        near_main = ndi.binary_dilation(main_mask)
        lobes = []
        for ident in (int(i) for i in np.unique(labels) if i and i != main):
            lobe = labels == ident
            size = int(lobe.sum())
            contact = lobe & near_main
            offset = nib.affines.apply_affine(volume.canonical.affine, np.argwhere(lobe).mean(axis=0) + lo) - main_center
            depth = float(dist[lobe].max())
            fraction = size / total
            auto = fraction <= AUTO_DROP_MAX_FRACTION and depth <= AUTO_DROP_MAX_DEPTH_MM
            lobes.append(dict(
                lobe_id=ident, volume_ml=round(size * float(np.prod(volume.spacing)) / 1000, 3),
                fraction_of_side=round(fraction, 3), depth_mm=round(depth, 2),
                neck_width_mm=round(2 * float(dist[contact].max()), 2) if contact.any() else None,
                touches_main=bool(contact.any()), offset_from_main_mm=[round(float(x), 1) for x in offset],
                position=_direction(offset, side), category='auto_drop' if auto else 'ambiguous',
                default_action='drop' if auto or (side in suspect_sides and 'medial' in _direction(offset, side)) else 'keep'))
        plans[side] = SideLobes(side, box, labels.astype(np.int32), main, lobes)
    return plans


def apply_lobe_plan(mask, plans, decisions=None):
    """Remove lobes per default actions overridden by validated agent decisions.

    ``decisions`` maps (side, lobe_id) -> 'drop' | 'keep' and may only refer to
    ambiguous lobes. Returns (new_mask, audit). The input array is not modified.
    """
    decisions = dict(decisions or {})
    known = {(side, lobe['lobe_id']): lobe for side, plan in plans.items() for lobe in plan.lobes}
    for key, action in decisions.items():
        if key not in known:
            raise ValueError(f'Lobe decision refers to an unknown lobe: {key}.')
        if action not in ('drop', 'keep'):
            raise ValueError('Lobe actions must be drop or keep.')
        if known[key]['category'] != 'ambiguous':
            raise ValueError('Only ambiguous lobes can be reviewed; clear leaks are fixed by the tool.')
    result = np.array(mask, dtype=np.uint8, copy=True)
    audit = {}
    for side, plan in plans.items():
        label = SIDE_LABELS[side]
        before = int(np.count_nonzero(mask == label))
        view = result[plan.box]
        removed, rows = 0, []
        for lobe in plan.lobes:
            key = (side, lobe['lobe_id'])
            action = decisions.get(key, lobe['default_action'])
            source = 'agent' if key in decisions else 'tool_default'
            voxels = (plan.labels == lobe['lobe_id']) & (view == label)
            if action == 'drop' and removed + int(voxels.sum()) > MAX_REMOVED_FRACTION * before:
                action, source = 'keep', 'budget_limit'
            if action == 'drop':
                view[voxels] = 0
                removed += int(voxels.sum())
            rows.append(dict(lobe, action=action, decided_by=source))
        after = int(np.count_nonzero(result == label))
        if not np.any((plan.labels == plan.main) & (view == label)):
            raise ValueError('Lobe pruning removed the main lobe; refusing.')
        audit[side] = dict(lobes=rows, voxels_before=before, voxels_after=after,
                           removed_fraction=round(1 - after / before, 4) if before else 0.0)
    if np.any((result != 0) & (result != np.asarray(mask))):
        raise ValueError('Lobe pruning may only remove voxels.')
    return result, audit


def ambiguous_lobes(plans):
    return [(side, lobe) for side, plan in plans.items() for lobe in plan.lobes if lobe['category'] == 'ambiguous']
