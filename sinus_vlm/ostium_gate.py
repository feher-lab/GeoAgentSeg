"""Ostium gate: where does the maxillary sinus end and the nasal cavity begin?

The sinus and the nasal cavity are one continuous air space through the ostium /
infundibulum (and accessory ostia), so there is no wall to follow there: the
boundary has to be PREDICTED. This tool makes the prediction explicit and bounded.

Geometry. A *conduit* is a thin part of the side mask (narrower than 2 x level)
that leads to deep air outside the mask. Thin parts that end blind (alveolar,
zygomatic, palatine recesses enclosed by bone) are not conduits and are never
touched. For each opening (*site*) the tool prepares nested cut positions, one per
level in ``LEVELS_MM``: cutting at level L closes the sinus where the channel
becomes narrower than 2 L mm. Small levels cut far out in the channel, large levels
cut close to the sinus body.

Decision. ``DEFAULT_LEVEL_MM`` is the data-validated prediction (NasalSeg, see
VALIDATION.md). The ostium agents (ostium_agents.py) may choose another prepared
level, or keep a site, per opening; they cannot draw anything else.

Guarantees: subtractive only; the sinus body is always kept; at most
``MAX_REMOVED_FRACTION`` of a side is removed; other labels are untouched.
"""
from dataclasses import dataclass, field

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from .lobes import SIDE_LABELS, _direction

LEVELS_MM = (1.0, 1.5, 2.0, 2.5, 3.0)
DEFAULT_LEVEL_MM = 2.0
DEEP_AIR_MM = 1.2            # outside air at least this far from any wall is a real space, not a rim
RECONSTRUCTION_SLACK_MM = 0.3
MAX_REMOVED_FRACTION = 0.35
REVIEW_MIN_ML = 0.05         # smaller sites just take the default
REVIEW_MAX_SITES = 4         # per side, largest first
LETTERS = 'ABCDE'            # one per level, A = farthest out in the channel
KEEP = 0.0


@dataclass
class SideGates:
    side: str
    box: tuple = field(repr=False)
    bands: np.ndarray = field(repr=False)    # 0 = body; i = removed from level LEVELS_MM[i-1] upwards
    sites: np.ndarray = field(repr=False)    # site id per voxel (0 = none)
    mask_region: np.ndarray = field(repr=False, default=None)   # the side mask inside ``box``
    rows: list = field(default_factory=list)


def _largest(mask):
    labels, count = ndi.label(mask)
    if count < 2:
        return mask
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    return labels == sizes.argmax()


def plan_gates(volume, mask, threshold=-300):
    """Describe every opening of each side and its nested cut positions."""
    spacing = np.asarray(volume.spacing, float)
    voxel_ml = float(np.prod(spacing)) / 1000
    plans = {}
    for side, label in SIDE_LABELS.items():
        whole = mask == label
        if not whole.any():
            continue
        pad = np.ceil(6 / spacing).astype(int)
        coords = np.argwhere(whole)
        lo = np.maximum(coords.min(axis=0) - pad, 0)
        hi = np.minimum(coords.max(axis=0) + pad + 1, mask.shape)
        box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        m = whole[box]
        data = volume.data[box]
        air = (data >= -1200) & (data < threshold)
        outside = air & ~m
        deep = outside & (ndi.distance_transform_edt(air, sampling=spacing) >= DEEP_AIR_MM)
        near_out = ndi.binary_dilation(deep, iterations=2)
        inside = ndi.distance_transform_edt(np.pad(m, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
        bands = np.zeros(m.shape, np.uint8)
        for index, level in enumerate(LEVELS_MM, start=1):
            core = inside >= level
            if not core.any():
                break
            core = _largest(core)
            body = m & (ndi.distance_transform_edt(~core, sampling=spacing) <= level + RECONSTRUCTION_SLACK_MM)
            pieces, count = ndi.label(m & ~body)
            if not count:
                continue
            open_ids = np.unique(pieces[near_out & (pieces > 0)])
            conduit = np.isin(pieces, open_ids)
            bands[conduit & (bands == 0)] = index
        sites, count = ndi.label(bands > 0, structure=np.ones((3, 3, 3)))
        body = m & (bands == 0)
        rows = []
        if count and body.any():
            body_centre = nib.affines.apply_affine(volume.canonical.affine, np.argwhere(body).mean(axis=0) + lo)
            to_body = ndi.distance_transform_edt(~body, sampling=spacing)
            outside_labels, _ = ndi.label(deep)
            outside_sizes = np.bincount(outside_labels.ravel())
            for ident in range(1, count + 1):
                where = sites == ident
                offset = nib.affines.apply_affine(volume.canonical.affine, np.argwhere(where).mean(axis=0) + lo) - body_centre
                beyond = np.unique(outside_labels[ndi.binary_dilation(where, iterations=2) & (outside_labels > 0)])
                rows.append(dict(
                    site_id=ident, position=_direction(offset, side),
                    offset_from_body_mm=[round(float(x), 1) for x in offset],
                    removed_ml_by_level={str(level): round(float((where & (bands <= i)).sum() * voxel_ml), 3)
                                         for i, level in enumerate(LEVELS_MM, start=1)},
                    length_mm=round(float(to_body[where].max()), 1),
                    width_mm=round(2 * float(inside[where].max()), 1),
                    air_beyond_ml=round(float(sum(outside_sizes[i] for i in beyond) * voxel_ml), 2),
                    default_level_mm=DEFAULT_LEVEL_MM))
        plans[side] = SideGates(side, box, bands, sites.astype(np.int32), m.copy(), rows)
    return plans


def review_sites(plans):
    """(side, row) pairs worth an agent's attention, largest first, bounded per side."""
    chosen = []
    for side, plan in plans.items():
        rows = [r for r in plan.rows if r['removed_ml_by_level'][str(LEVELS_MM[-1])] >= REVIEW_MIN_ML]
        rows.sort(key=lambda r: -r['removed_ml_by_level'][str(LEVELS_MM[-1])])
        chosen += [(side, row) for row in rows[:REVIEW_MAX_SITES]]
    return chosen


def apply_gates(mask, plans, choices=None):
    """Cut every site at its chosen level (default ``DEFAULT_LEVEL_MM``; ``KEEP`` = 0).

    ``choices`` maps (side, site_id) -> level in ``LEVELS_MM`` or ``KEEP``. Returns
    (new_mask, audit); the input is not modified.
    """
    choices = dict(choices or {})
    known = {(side, row['site_id']) for side, plan in plans.items() for row in plan.rows}
    for key, level in choices.items():
        if key not in known:
            raise ValueError(f'Ostium decision refers to an unknown site: {key}.')
        if level != KEEP and level not in LEVELS_MM:
            raise ValueError('Ostium cut level must be one of the prepared levels or keep.')
    result = np.array(mask, dtype=np.uint8, copy=True)
    audit = {}
    for side, plan in plans.items():
        label = SIDE_LABELS[side]
        view = result[plan.box]
        before = int(np.count_nonzero(view == label))
        budget = MAX_REMOVED_FRACTION * before
        removed, rows = 0, []
        # Largest requested removals last, so the budget protects against the big ones.
        order = sorted(plan.rows, key=lambda r: r['removed_ml_by_level'][str(LEVELS_MM[-1])])
        for row in order:
            key = (side, row['site_id'])
            level = choices.get(key, DEFAULT_LEVEL_MM)
            source = 'agents' if key in choices else 'tool_default'
            where = plan.sites == row['site_id']
            applied = level
            while applied != KEEP:
                cut = where & (plan.bands <= LEVELS_MM.index(applied) + 1) & (view == label)
                if removed + int(cut.sum()) <= budget:
                    break
                # Over budget: fall back to a cut farther out in the channel, then to keep.
                position = LEVELS_MM.index(applied)
                applied = LEVELS_MM[position - 1] if position else KEEP
                source = 'budget_limit'
            count = 0
            if applied != KEEP:
                view[cut] = 0
                count = int(cut.sum())
                removed += count
            rows.append(dict(row, level_mm=applied, requested_level_mm=level, decided_by=source, removed_voxels=count))
        if before and not np.any((plan.bands == 0) & (view == label)):
            raise ValueError('The ostium gate removed the sinus body; refusing.')
        after = int(np.count_nonzero(view == label))
        audit[side] = dict(sites=sorted(rows, key=lambda r: r['site_id']), voxels_before=before, voxels_after=after,
                           removed_fraction=round(1 - after / before, 4) if before else 0.0)
    if np.any((result != 0) & (result != np.asarray(mask))):
        raise ValueError('The ostium gate may only remove voxels.')
    return result, audit
