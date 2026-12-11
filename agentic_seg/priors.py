"""Deterministic position prior: the default of the selection decision.

The prior is what the pipeline does without a model, what fills a target the model
left out, and what a model's answer is checked against. It is declared per target
in the task spec (gates and score weights over a few geometric features) and
evaluated in a frame derived from the body in the scan, so nothing is trained.

It generalises ``sinus_vlm.completion`` (lateral cavity, mirror image of the other
side); with the maxillary-sinus spec it applies the same rule.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import nibabel as nib
import numpy as np

PAIR_BONUS = 2.0          # a mirror-consistent pair beats a single side
MIRROR_WEIGHT = 0.1       # score penalty per mm of mirror distance


@dataclass(frozen=True)
class Frame:
    midline_x_mm: float
    y_lo: float
    y_hi: float
    z_lo: float
    z_hi: float

    def to_dict(self):
        return {k: round(v, 2) for k, v in self.__dict__.items()}


def body_frame(scan, tissue_hu=-500.0) -> Frame:
    """Midline and anterior-posterior / inferior-superior extent of the body (world mm).

    Extents are the 2nd to 98th percentile of the tissue voxels along each axis, as in
    the sinus pipeline, so thin protrusions and noise do not move the frame.
    """
    stride = np.maximum(1, np.rint(2.0 / scan.spacing).astype(int))
    body = scan.data[::stride[0], ::stride[1], ::stride[2]] > tissue_hu
    centre_index = np.array(scan.shape) / 2.0

    def world(axis, index):
        point = centre_index.copy(); point[axis] = index * stride[axis]
        return float(nib.affines.apply_affine(scan.affine, point)[axis])

    limits = []
    for axis in range(3):
        counts = body.sum(axis=tuple(k for k in range(3) if k != axis)).astype(float)
        if counts.sum() == 0:
            limits.append((world(axis, 0), world(axis, body.shape[axis] - 1)))
            continue
        cumulative = np.cumsum(counts) / counts.sum()
        limits.append((world(axis, int(np.searchsorted(cumulative, 0.02))),
                       world(axis, int(np.searchsorted(cumulative, 0.98)))))
    (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = limits
    return Frame((x_lo + x_hi) / 2, y_lo, y_hi, z_lo, z_hi)


def anchor_frame(scan, masks, fallback=None):
    """A frame spanned by already segmented structures instead of the whole body.

    ``masks`` is {name: boolean mask}. The midline is the mean of the anchors' centroids
    (two contralateral anchors give the true midline); ``ap`` and ``si`` then run from 0
    to 1 across the anchors' anterior-posterior and inferior-superior extent, below 0
    and above 1 outside it. Unlike the body frame this does not depend on how the scan
    was cropped. With no anchor the ``fallback`` frame is returned.
    """
    points = [np.argwhere(mask) for mask in masks.values() if mask is not None and mask.any()]
    if not points:
        return fallback
    world = [nib.affines.apply_affine(scan.affine, p) for p in points]
    everything = np.concatenate(world)
    midline = float(np.mean([w[:, 0].mean() for w in world])) if len(world) > 1 or fallback is None \
        else fallback.midline_x_mm
    return Frame(midline, float(everything[:, 1].min()), float(everything[:, 1].max()),
                 float(everything[:, 2].min()), float(everything[:, 2].max()))


def candidate_features(candidate, frame):
    """Geometric features of one option. All lengths in mm, RAS (+x = patient right).

    ``ap`` and ``si`` are the centre's position inside the body extent: 0 = most
    posterior / inferior, 1 = most anterior / superior.
    """
    x, y, z = candidate['center_ras_mm']
    ex, ey, ez = candidate.get('extent_mm') or (0.0, 0.0, 0.0)
    dx = x - frame.midline_x_mm
    volume = float(candidate['volume_ml'])
    return dict(
        volume_ml=volume, log_volume=math.log(max(volume, 1e-6)),
        x_mm=dx, right_mm=dx, left_mm=-dx, lateral_mm=abs(dx),
        ap=(y - frame.y_lo) / max(1e-6, frame.y_hi - frame.y_lo),
        si=(z - frame.z_lo) / max(1e-6, frame.z_hi - frame.z_lo),
        extent_x_mm=ex, extent_y_mm=ey, extent_z_mm=ez,
        elongation_z=ez / max(1e-6, math.sqrt(max(ex * ey, 1e-12))),
        mean_hu=float(candidate.get('mean_hu', 0.0)),
        touches_z=1.0 if candidate.get('touches_z_boundary') else 0.0,
        touches_edge=1.0 if candidate.get('touches_xy_boundary') else 0.0)


def passes(features, gates):
    for name, (low, high) in gates.items():
        value = features[name]
        if (low is not None and value < low) or (high is not None and value > high):
            return False
    return True


def _score(features, weights):
    return sum(weight * features[name] for name, weight in weights.items())


def mirror_distance(a, b, frame):
    ax, ay, az = a['center_ras_mm']; bx, by, bz = b['center_ras_mm']
    return math.dist((ax, ay, az), (2 * frame.midline_x_mm - bx, by, bz))


def _partner(spec, target):
    if target.prior.mirror_of:
        return spec.target(target.prior.mirror_of)
    for other in spec.targets:
        if other.prior.mirror_of == target.name:
            return other
    return None


def rank(target, candidates, features, frame, other=None, exclude=()):
    """Options that may be this target, best first: [(score, candidate, evidence)]."""
    rows = []
    for c in candidates:
        if c['id'] in exclude or not passes(features[c['id']], target.prior.gates):
            continue
        score = _score(features[c['id']], target.prior.score)
        evidence = {name: round(features[c['id']][name], 2)
                    for name in {**target.prior.gates, **target.prior.score}}
        if other is not None:
            mirror = mirror_distance(c, other, frame)
            if mirror > target.prior.max_mirror_mm or \
                    c['volume_ml'] < target.prior.min_mirror_volume_ratio * other['volume_ml']:
                continue
            score -= MIRROR_WEIGHT * mirror
            evidence['mirror_distance_mm'] = round(mirror, 1)
        rows.append((score, c, evidence))
    rows.sort(key=lambda row: -row[0])
    return rows


def default_selection(spec, candidates, frame, fixed=None):
    """Fill every target that has no choice yet: ({target: [ids]}, audit).

    ``fixed`` holds choices that are kept as they are (a model's valid answers); the
    prior never changes them and never reuses their options.
    """
    from .operators import conflicts
    features = {c['id']: candidate_features(c, frame) for c in candidates}
    by_id = {c['id']: c for c in candidates}
    clash = conflicts(candidates)        # a region and its parts exclude each other (two-level options)
    chosen = {name: list(ids) for name, ids in (fixed or {}).items() if ids}
    used = set()

    def use(ids):
        for i in ids:
            used.add(i); used.update(clash.get(i, ()))
    use(i for ids in chosen.values() for i in ids)
    audit = dict(frame=frame.to_dict(), filled=[], unresolved=[])

    def fill(target, rows):
        take, blocked = [], set()
        for row in rows:
            if len(take) >= target.max_parts:
                break
            if row[1]['id'] in blocked:
                continue
            take.append(row); blocked |= clash.get(row[1]['id'], set())
        chosen[target.name] = [c['id'] for _, c, _ in take]
        use(chosen[target.name])
        for score, c, evidence in take:
            audit['filled'].append({**evidence, 'target': target.name, 'candidate_id': c['id'],
                                    'volume_ml': c['volume_ml'], 'score': round(score, 3)})

    # Mirrored pairs with neither side known: the best mirror-consistent pair, or the
    # best single side when no pair exists (the other one may be absent or opacified).
    done = set(); single = set()
    for target in spec.targets:
        partner = _partner(spec, target)
        if partner is None or target.name in chosen or partner.name in chosen or target.name in done:
            continue
        done.update((target.name, partner.name))
        first, second = rank(target, candidates, features, frame, exclude=used), \
            rank(partner, candidates, features, frame, exclude=used)
        best = None
        for s1, c1, e1 in first:
            for s2, c2, e2 in second:
                mirror = mirror_distance(c1, c2, frame)
                if c1['id'] == c2['id'] or c2['id'] in clash.get(c1['id'], ()) or mirror > target.prior.max_mirror_mm:
                    continue
                score = s1 + s2 - MIRROR_WEIGHT * mirror + PAIR_BONUS
                if best is None or score > best[0]:
                    extra = dict(mirror_distance_mm=round(mirror, 1))
                    best = (score, [(target, (s1, c1, {**e1, **extra})), (partner, (s2, c2, {**e2, **extra}))])
        for side, rows in ((target, first), (partner, second)):
            if rows and (best is None or rows[0][0] > best[0]):
                best = (rows[0][0], [(side, rows[0])])
        for side, row in (best[1] if best else []):
            fill(side, [row])
        if best is None or len(best[1]) == 1:
            single.update({target.name, partner.name} - set(chosen))
    for target in spec.targets:
        if target.name in chosen:
            continue
        partner = _partner(spec, target)
        other = by_id.get(chosen[partner.name][0]) if partner is not None and partner.name in chosen else None
        if (partner is not None and other is None) or target.name in single:
            audit['unresolved'].append(dict(target=target.name, reason='no_option_passes_the_prior_gates'))
            continue
        rows = rank(target, candidates, features, frame, other=other, exclude=used)
        if not rows:
            audit['unresolved'].append(dict(target=target.name, reason='no_option_passes_the_prior_gates'))
            continue
        fill(target, rows)
    return {t.name: chosen[t.name] for t in spec.targets if t.name in chosen}, audit
