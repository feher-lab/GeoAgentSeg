"""Completeness guarantee: every aerated maxillary sinus gets a mask.

The identifier (a vision model) may leave a side out, typically because the best
candidate also contains a little nasal/ethmoid air ("merged"). Leaving the side
empty is not an acceptable result: the leak is removed later by lobe pruning and
the boundary agents, so the side must still be selected. This module fills a
missing side with a deterministic anatomical prior and repairs a left/right mix-up.

Prior (validated on NasalSeg, see VALIDATION.md): the maxillary sinus is the large
air cavity clearly lateral to the head midline; when the other side is known, the
wanted candidate is the one closest to its mirror image.

A side stays empty only when no candidate passes the gates (e.g. an opacified
sinus without an aerated lumen); that is reported, never guessed.
"""
import math

import nibabel as nib
import numpy as np

MIN_LATERAL_MM = 10.0        # candidate centre must be this far from the midline
MAX_MIRROR_MM = 20.0         # distance to the mirrored opposite sinus
MIN_VOLUME_ML = 0.5
MIN_VOLUME_RATIO = 0.05      # versus the opposite sinus
PAIR_BONUS = 2.0            # a mirror-consistent pair beats a single side
SIGN = {'left': -1.0, 'right': 1.0}   # RAS: +x is patient right


def midline_x(volume):
    """World x of the head midline from the soft-tissue extent."""
    body = volume.small > -500
    xs = np.nonzero(body.any(axis=(1, 2)))[0]
    if not len(xs):
        return float(nib.affines.apply_affine(volume.canonical.affine, np.array(volume.data.shape) / 2)[0])
    counts = body.sum(axis=(1, 2)).astype(float)
    cumulative = np.cumsum(counts) / counts.sum()
    lo = int(np.searchsorted(cumulative, 0.02)); hi = int(np.searchsorted(cumulative, 0.98))
    centre = (lo + hi) / 2 * float(volume.stride[0])
    return float(nib.affines.apply_affine(volume.canonical.affine, [centre, 0, 0])[0])


def _mirror_distance(candidate, other, mid):
    x, y, z = candidate['center_ras_mm']
    ox, oy, oz = other['center_ras_mm']
    return math.dist((x, y, z), (2 * mid - ox, oy, oz))


def rank_side(candidates, side, mid, other=None, exclude=()):
    """Candidates that may be this side's maxillary sinus, best first, with scores."""
    rows = []
    for c in candidates:
        if c['id'] in exclude or c['volume_ml'] < MIN_VOLUME_ML:
            continue
        lateral = SIGN[side] * (c['center_ras_mm'][0] - mid)
        if lateral < MIN_LATERAL_MM:
            continue
        score = math.log(c['volume_ml']) + 0.06 * lateral
        mirror = None
        if other is not None:
            mirror = _mirror_distance(c, other, mid)
            if mirror > MAX_MIRROR_MM or c['volume_ml'] < MIN_VOLUME_RATIO * other['volume_ml']:
                continue
            score -= mirror / 10
        rows.append((score, c, dict(lateral_mm=round(lateral, 1),
                                    mirror_distance_mm=None if mirror is None else round(mirror, 1))))
    rows.sort(key=lambda row: -row[0])
    return rows


def complete_selection(volume, candidates, selections):
    """Return (selections, audit). Never removes or changes a consistent model choice."""
    mid = midline_x(volume)
    by_id = {c['id']: c for c in candidates}
    chosen = {s['side']: dict(s) for s in selections}
    audit = dict(midline_x_mm=round(mid, 2), filled=[], repaired=[], unresolved=[])
    # 1. A choice on the wrong side of the midline, or a left/right swap, is replaced.
    for side in ('left', 'right'):
        item = chosen.get(side)
        if item and SIGN[side] * (by_id[item['candidate_id']]['center_ras_mm'][0] - mid) < 0:
            audit['repaired'].append(dict(side=side, candidate_id=item['candidate_id'], reason='wrong_side_of_midline'))
            del chosen[side]
    # 2. Fill what is missing. With one side known, it anchors the other (mirror
    #    image). With none, the best mirror-consistent PAIR is taken, or the best
    #    single side when no pair exists (e.g. the other sinus is opacified).
    def fill(side, candidate, evidence):
        chosen[side] = dict(side=side, candidate_id=candidate['id'], confidence=None,
                            reason='Filled by the anatomical prior because the identifier left this side out; '
                                   'leaks are removed by the later trimming steps.',
                            source='anatomical_completion')
        audit['filled'].append(dict(side=side, candidate_id=candidate['id'], volume_ml=candidate['volume_ml'], **evidence))

    if not chosen:
        left, right = rank_side(candidates, 'left', mid), rank_side(candidates, 'right', mid)
        best = None
        for ls, lc, le in left:
            for rs, rc, re in right:
                mirror = _mirror_distance(lc, rc, mid)
                if lc['id'] == rc['id'] or mirror > MAX_MIRROR_MM:
                    continue
                score = ls + rs - mirror / 10 + PAIR_BONUS
                if best is None or score > best[0]:
                    best = (score, [('left', lc, dict(le, mirror_distance_mm=round(mirror, 1))),
                                    ('right', rc, dict(re, mirror_distance_mm=round(mirror, 1)))])
        for side, ranked in (('left', left), ('right', right)):
            if ranked and (best is None or ranked[0][0] > best[0]):
                best = (ranked[0][0], [(side, ranked[0][1], ranked[0][2])])
        for side, candidate, evidence in (best[1] if best else []):
            fill(side, candidate, evidence)
    for side, opposite in (('left', 'right'), ('right', 'left')):
        if side in chosen:
            continue
        if opposite not in chosen or any(f['side'] == opposite for f in audit['filled']) and not selections:
            audit['unresolved'].append(dict(side=side, reason='no_candidate_passes_the_anatomical_gates'))
            continue
        other = by_id[chosen[opposite]['candidate_id']]
        ranked = rank_side(candidates, side, mid, other, exclude={item['candidate_id'] for item in chosen.values()})
        if not ranked:
            audit['unresolved'].append(dict(side=side, reason='no_candidate_passes_the_anatomical_gates'))
            continue
        fill(side, ranked[0][1], ranked[0][2])
    result = [chosen[side] for side in ('left', 'right') if side in chosen]
    return result, audit


def cross_check(volume, candidates, selections):
    """Sides where the identifier's choice is not what the anatomical prior expects.

    The prior is right in about 99% of NasalSeg sides, so a disagreement is a cheap, strong
    signal that the identifier may have named the wrong cavity with high confidence (as
    happened with a small sinus pair in the model benchmark). Returns a list of
    dict(side, chosen_id, prior_id, reason); empty when both agree or the prior has no view.
    """
    mid = midline_x(volume)
    by_id = {c['id']: c for c in candidates}
    chosen = {s['side']: s['candidate_id'] for s in selections if s.get('source') != 'anatomical_completion'}
    expected, _ = complete_selection(volume, candidates, [])
    prior = {s['side']: s['candidate_id'] for s in expected}
    disputes = []
    for side, ident in chosen.items():
        want = prior.get(side)
        if want is None or want == ident or ident not in by_id:
            continue
        mine, theirs = by_id[ident], by_id[want]
        lateral = SIGN[side] * (mine['center_ras_mm'][0] - mid)
        reasons = []
        if lateral < MIN_LATERAL_MM:
            reasons.append(f'the chosen cavity lies only {lateral:.0f} mm from the midline')
        if theirs['volume_ml'] >= 1.5 * mine['volume_ml']:
            reasons.append(f"another lateral cavity is larger ({theirs['volume_ml']:.1f} vs {mine['volume_ml']:.1f} mL)")
        reasons.append('the position prior expects candidate ' + str(want))
        disputes.append(dict(side=side, chosen_id=ident, prior_id=want, reason='; '.join(reasons)))
    return disputes
