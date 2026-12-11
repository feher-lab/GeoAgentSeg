"""Constrained local edits of an existing maxillary air-space segmentation.

Physical distances refer to voxel-centre EDTs on the supplied canonical grid,
not a claim of medically exact sinus boundaries. Morphology is limited to each
original side's bounding box plus a 1 mm halo. The original anchor must stay
fixed across all refinement rounds, preventing cumulative outward drift.
"""
import math

import numpy as np
from scipy import ndimage as ndi


SIDES = {'left': 1, 'right': 2}
OPTIONS = ('keep', 'tight', 'smooth', 'relaxed', 'edge')
MAX_DISTANCE_MM = 1.0
RELAXED_DISTANCE_MM = 0.6
CORE_DISTANCE_MM = 1.0
MAX_CHANGED_FRACTION = 0.12
_TOLERANCE = 1e-6
_CONNECTIVITY = ndi.generate_binary_structure(3, 1)


def _inputs(volume, mask, anchor=None, threshold=-300.0):
    data = np.asarray(volume.data)
    spacing = np.asarray(volume.spacing, dtype=float)
    if data.ndim != 3 or spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('Expected a 3D canonical CT with finite positive spacing.')
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not -1200 < threshold < 0:
        raise ValueError('The working-air threshold must lie in (-1200, 0).')
    for array in (mask, anchor) if anchor is not None else (mask,):
        if not isinstance(array, np.ndarray) or array.dtype != np.uint8 or array.shape != data.shape:
            raise ValueError('Masks must be canonical uint8 arrays matching the CT shape.')
        # uint8 cannot contain negatives/NaN: a maximum verifies the exact same
        # label contract without hundreds of strided np.isin passes on real CT.
        if int(array.max(initial=0)) > 2:
            raise ValueError('Masks may contain only labels 0, 1 and 2.')
    # scipy's object scan visits C order. Normalize once per validation/build,
    # otherwise flipped/Fortran NIfTI storage causes costly strided traversals.
    return data, spacing, np.ascontiguousarray(mask if anchor is None else anchor)


def _budget(count):
    # One voxel is the minimum representable edit for tiny synthetic regions.
    # It never permits creation of a missing side or removal of an entire side.
    return max(1, int(math.floor(MAX_CHANGED_FRACTION * count))) if count else 0


def _side_roi(anchor, label, spacing):
    boxes = ndi.find_objects(anchor, max_label=2)
    box = boxes[label - 1]
    if box is None:
        return None
    padding = np.ceil(MAX_DISTANCE_MM / spacing).astype(int) + 1
    return tuple(slice(max(0, axis.start - int(pad)), min(size, axis.stop + int(pad)))
                 for axis, pad, size in zip(box, padding, anchor.shape))


def _inside_distance(binary, spacing):
    # Padding is essential when an original side touches a CT/ROI boundary.
    return ndi.distance_transform_edt(np.pad(binary, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]


def _core(binary, spacing):
    return binary & (_inside_distance(binary, spacing) >= CORE_DISTANCE_MM - _TOLERANCE)


def validate_refined_mask(volume, anchor, newmask, *, threshold=-300.0):
    """Reject edits outside the fixed anchor's shell, air rules or side budget.

    A per-side budget is floor(12% of anchor voxels), with a one-voxel minimum
    for tiny arrays. Every resulting component must overlap that side's anchor.
    """
    data, spacing, anchor = _inputs(volume, newmask, anchor, threshold)
    # Never change one original nonzero side directly into the other side.
    if np.any((anchor != 0) & (newmask != 0) & (anchor != newmask)):
        raise ValueError('Refinement cannot relabel or cross the original left/right sides.')
    for side, label in SIDES.items():
        anchor_count = int(np.count_nonzero(anchor == label))
        new_count = int(np.count_nonzero(newmask == label))
        if not anchor_count:
            if new_count:
                raise ValueError(f'{side}: cannot add a side absent from the anchor.')
            continue
        if not new_count:
            raise ValueError(f'{side}: cannot remove an entire original side.')
        changed_count = int(np.count_nonzero((anchor == label) != (newmask == label)))
        if changed_count > _budget(anchor_count):
            raise ValueError(f'{side}: edit exceeds the 12% anchor voxel budget.')
        roi = _side_roi(anchor, label, spacing)
        original = anchor[roi] == label
        updated = newmask[roi] == label
        # No label of this side may exist outside the bounded local ROI.
        if int(np.count_nonzero(updated)) != new_count:
            raise ValueError(f'{side}: edit lies outside the local anchor bounding box.')
        removed = original & ~updated
        added = updated & ~original
        if np.any(removed & _core(original, spacing)):
            raise ValueError(f'{side}: the >=1 mm interior core must be preserved.')
        if np.any(added):
            outside_distance = ndi.distance_transform_edt(~original, sampling=spacing)
            if np.any(added & (outside_distance > MAX_DISTANCE_MM + _TOLERANCE)):
                raise ValueError(f'{side}: additions exceed the 1 mm anchor boundary shell.')
            values = data[roi][added]
            if not np.isfinite(values).all() or np.any(values < -1200) or np.any(values >= threshold):
                raise ValueError(f'{side}: added voxels must be finite working-air intensities [-1200, threshold).')
        components, count = ndi.label(updated, structure=_CONNECTIVITY)
        anchored_components = np.unique(components[original & updated])
        if any(component not in anchored_components for component in range(1, count + 1)):
            raise ValueError(f'{side}: refinement cannot add a disconnected, unanchored island.')
    return None


def _fit_budget(current, original, desired, scores, label):
    """Prioritize undoing prior changes, then use the remaining fixed budget."""
    present = current == label
    anchor_side = original == label
    delta = desired != present
    undo = delta & (desired == anchor_side)
    result = present.copy()
    result[undo] = desired[undo]
    remaining = _budget(int(np.count_nonzero(anchor_side))) - int(np.count_nonzero(result != anchor_side))
    extra = np.flatnonzero(delta & ~undo)
    if remaining > 0 and extra.size:
        # Stable sorting makes tied voxel choices deterministic across runs.
        ranks = np.argsort(-np.asarray(scores).ravel()[extra], kind='stable')
        selected = extra[ranks[:remaining]]
        result.ravel()[selected] = desired.ravel()[selected]
    return result


def _propose_side(data, spacing, anchor_roi, current_roi, label, option, threshold,
                  style_bias=0.0, diagnostics=None):
    original = anchor_roi == label
    present = current_roi == label
    core = _core(original, spacing)
    air = np.isfinite(data) & (data >= -1200) & (data < threshold)
    distance = ndi.distance_transform_edt(~original, sampling=spacing)
    can_add = (current_roi == 0) & ((anchor_roi == 0) | original) & air & (distance <= MAX_DISTANCE_MM + _TOLERANCE)
    can_remove = present & ~core
    if option == 'tight':
        remove = can_remove & np.isfinite(data) & (data >= threshold - 100)
        desired = present & ~remove
        scores = np.where(np.isfinite(data), data - (threshold - 100), -np.inf)
    elif option == 'relaxed':
        near_current = ndi.distance_transform_edt(~present, sampling=spacing)
        add = can_add & (near_current <= RELAXED_DISTANCE_MM + _TOLERANCE)
        desired = present | add
        scores = RELAXED_DISTANCE_MM - near_current
    elif option == 'smooth':
        blurred = ndi.gaussian_filter(present.astype(np.float32), sigma=0.5 / spacing,
                                      mode='constant', cval=0, truncate=3.0)
        desired = (present & ~(can_remove & (blurred < 0.5))) | (can_add & (blurred >= 0.5))
        scores = np.abs(blurred - 0.5)
    elif option == 'edge':
        from .boundary_energy import optimize_boundary, energy_value
        side = next(s for s, value in SIDES.items() if value == label)
        if not np.isfinite(data).all():
            if diagnostics is not None:
                diagnostics[side] = dict(status='kept', reason='nonfinite_intensities')
            return present.copy()
        desired, scores, record = optimize_boundary(data, spacing, original, present,
            can_remove | can_add, budget=_budget(int(original.sum())), style_bias=style_bias)
        # The local energy cannot enforce graph connectivity by itself. Project
        # away wholly new islands, then verify the actual feasible energy again.
        components, _ = ndi.label(desired, structure=_CONNECTIVITY)
        connected = np.unique(components[original & desired])
        unanchored = desired & ~np.isin(components, connected)
        if np.any(unanchored):
            desired = desired & ~unanchored
            projected_energy = energy_value(data, spacing, original, desired, style_bias=style_bias)
            record['connectivity_projection'] = dict(removed_unanchored_voxels=int(unanchored.sum()),
                solver_energy=record['final_energy'], projected_energy=projected_energy)
            record['energy_trace_scope'] = 'coordinate_descent_before_connectivity_projection'
            record['solver_final_energy'] = record['final_energy']
            if projected_energy > record['initial_energy'] + max(1e-5, abs(record['initial_energy']) * 1e-7):
                desired = present.copy()
                record['connectivity_projection']['fallback'] = 'keep_energy_guard'
                projected_energy = record['initial_energy']
            record['final_energy'] = projected_energy
            record['changed_voxels'] = int(np.count_nonzero(desired != present))
            record['fixed_anchor_changed_voxels'] = int(np.count_nonzero(desired != original))
        if diagnostics is not None:
            diagnostics[side] = dict(record, status='proposed')
        return desired
    else:
        return present.copy()
    return _fit_budget(current_roi, anchor_roi, desired, scores, label)


def build_variants(volume, mask, anchor_mask=None, *, threshold=-300.0,
                   style_bias=0.0, diagnostics=None, requested_options=None):
    """Return legacy alternatives plus an edge-aware 3D energy proposal.

    Unsafe proposals fall back to the unchanged input. All operations stay in
    the fixed anchor's local ROIs, and every returned variant passes validation.
    """
    data, spacing, anchor = _inputs(volume, mask, anchor_mask, threshold)
    validate_refined_mask(volume, anchor, mask, threshold=threshold)
    variants = {'keep': mask.copy()}
    requested = set(OPTIONS if requested_options is None else requested_options)
    if requested - set(OPTIONS):
        raise ValueError('Unknown refinement alternative requested.')
    for option in OPTIONS[1:]:
        if option not in requested:
            continue
        refined = mask.copy()
        for label in SIDES.values():
            roi = _side_roi(anchor, label, spacing)
            if roi is None:
                continue
            proposed = _propose_side(data[roi], spacing, anchor[roi], mask[roi], label, option, threshold,
                                     style_bias=style_bias, diagnostics=diagnostics if option == 'edge' else None)
            base = mask[roi] == label
            target = refined[roi]
            target[base & ~proposed & (target == label)] = 0
            # Changes by the other side are never overwritten.
            target[~base & proposed & (target == 0)] = label
        try:
            validate_refined_mask(volume, anchor, refined, threshold=threshold)
        except ValueError as error:
            refined = mask.copy()
            if option == 'edge' and diagnostics is not None:
                diagnostics['validation'] = dict(status='rejected', reason=str(error), fallback='keep')
        else:
            if option == 'edge' and diagnostics is not None:
                diagnostics['validation'] = dict(status='passed')
        variants[option] = refined
    return variants


PLANE_AXES = {'coronal': 1, 'axial': 2}


def _validated_edits(edits, shape):
    """Edits name an inclusive slice range on one plane.

    Preferred form: {side, plane: coronal|axial, start, end, option, reason}.
    Legacy axial form {side, z_start, z_end, option, reason} is still accepted.
    """
    if not isinstance(edits, list):
        raise ValueError('Refinement edits must be a list.')
    occupied = {(side, plane): [] for side in SIDES for plane in PLANE_AXES}
    normalized = []
    modern, legacy = {'side', 'plane', 'start', 'end', 'option', 'reason'}, {'side', 'z_start', 'z_end', 'option', 'reason'}
    for index, edit in enumerate(edits):
        if not isinstance(edit, dict) or not (set(edit) <= modern or set(edit) <= legacy):
            raise ValueError('Each edit must contain only side, plane, start, end, option and reason '
                             '(or the legacy side, z_start, z_end, option, reason).')
        side, option = edit.get('side'), edit.get('option')
        if not isinstance(side, str) or side not in SIDES:
            raise ValueError('Unknown refinement side; use left or right.')
        if not isinstance(option, str) or option not in OPTIONS:
            raise ValueError('Unknown refinement option.')
        if 'z_start' in edit or 'z_end' in edit:
            plane, start, end = 'axial', edit.get('z_start'), edit.get('z_end')
        else:
            plane, start, end = edit.get('plane', 'coronal'), edit.get('start'), edit.get('end')
        if plane not in PLANE_AXES:
            raise ValueError('Edit plane must be coronal or axial.')
        size = shape[PLANE_AXES[plane]]
        if type(start) is not int or type(end) is not int or not 0 <= start <= end < size:
            raise ValueError(f'Edit {plane} start/end must be inclusive integer indices within the CT.')
        reason = edit.get('reason', '')
        if not isinstance(reason, str):
            raise ValueError('The edit reason must be text.')
        if any(not (end < old_start or start > old_end) for old_start, old_end in occupied[(side, plane)]):
            raise ValueError('Duplicate or overlapping ranges on the same plane for the same side are not allowed.')
        occupied[(side, plane)].append((start, end))
        entry = dict(index=index, side=side, option=option, plane=plane, start=start, end=end, reason=reason)
        if plane == 'axial':
            entry.update(z_start=start, z_end=end)
        normalized.append(entry)
    return normalized


def apply_edits(volume, mask, edits, anchor_mask=None, *, threshold=-300.0, style_bias=0.0):
    """Apply chosen variant segments, rejecting unsafe edits with an audit.

    Invalid edit structures raise before anything is applied. An individually
    unsafe edit is rejected without mutating the current result; audit entries
    use status applied/kept/rejected and include a rejection_reason when needed.
    """
    _, spacing, anchor = _inputs(volume, mask, anchor_mask, threshold)
    normalized = _validated_edits(edits, mask.shape)
    if not normalized:
        validate_refined_mask(volume, anchor, mask, threshold=threshold)
        return mask.copy(), []
    variants = build_variants(volume, mask, anchor, threshold=threshold, style_bias=style_bias,
                             requested_options={edit['option'] for edit in normalized})
    refined = mask.copy()
    audit = []
    for edit in normalized:
        entry = dict(edit, status='kept', changed_voxels=0)
        label = SIDES[edit['side']]
        roi = _side_roi(anchor, label, spacing)
        if edit['option'] == 'keep':
            audit.append(entry)
            continue
        if roi is None:
            entry.update(status='rejected', rejection_reason='The anchor has no such side; no side may be invented.')
            audit.append(entry)
            continue
        axis = PLANE_AXES[edit['plane']]
        lo, hi = max(roi[axis].start, edit['start']), min(roi[axis].stop, edit['end'] + 1)
        if lo >= hi:
            entry.update(status='rejected', rejection_reason=f"The selected {edit['plane']} range lies outside this side's local anchor ROI.")
            audit.append(entry)
            continue
        selected_roi = list(roi); selected_roi[axis] = slice(lo, hi); selected_roi = tuple(selected_roi)
        proposal = variants[edit['option']][selected_roi]
        candidate = refined.copy()
        target = candidate[selected_roi]
        target[(target == label) & (proposal != label)] = 0
        target[(target == 0) & (proposal == label)] = label
        # Explicitly protect all currently labelled voxels from side reassignment.
        if np.any((refined != 0) & (candidate != 0) & (refined != candidate)):
            entry.update(status='rejected', rejection_reason='An edit cannot relabel another side.')
            audit.append(entry)
            continue
        try:
            validate_refined_mask(volume, anchor, candidate, threshold=threshold)
            if edit['option'] == 'edge':
                from .boundary_energy import energy_value
                original = anchor[roi] == label
                before_energy = energy_value(volume.data[roi], spacing, original,
                                              refined[roi] == label, style_bias=style_bias)
                after_energy = energy_value(volume.data[roi], spacing, original,
                                             candidate[roi] == label, style_bias=style_bias)
                entry['boundary_energy'] = dict(before=before_energy, after=after_energy)
                if after_energy > before_energy + max(1e-5, abs(before_energy) * 1e-7):
                    raise ValueError('The selected slice range increases the 3D boundary energy; retain parent mask.')
        except ValueError as error:
            entry.update(status='rejected', rejection_reason=str(error))
        else:
            changed = int(np.count_nonzero(candidate != refined))
            refined = candidate
            entry.update(status='applied' if changed else 'kept', changed_voxels=changed)
        audit.append(entry)
    return refined, audit


def variant_summary(volume, mask, variants):
    """Return per-option, per-side edit counts relative to the provided mask."""
    _inputs(volume, mask)
    if not isinstance(variants, dict) or set(variants) != set(OPTIONS):
        raise ValueError('Expected all named refinement variants.')
    descriptions = {
        'keep': '保留当前边界',
        'tight': '在可编辑壳层中收紧较高工作强度的边缘',
        'smooth': '使用 0.5 mm Gaussian 建议局部小幅修整',
        'relaxed': '在 0.6 mm 邻域恢复允许的含气体素',
        'edge': '三维对比敏感边界能量：强度、物理间距、形状锚点和有限偏好',
    }
    summary = {}
    for option in OPTIONS:
        refined = variants[option]
        _inputs(volume, refined)
        sides = {}
        for side, label in SIDES.items():
            previous, current = mask == label, refined == label
            count = int(np.count_nonzero(previous))
            added = int(np.count_nonzero(~previous & current))
            removed = int(np.count_nonzero(previous & ~current))
            sides[side] = dict(added=added, removed=removed, changed=added + removed,
                               reference_voxels=count, changed_fraction=(added + removed) / count if count else 0.0)
        changed = int(np.count_nonzero(mask != refined))
        summary[option] = dict(description=descriptions[option], changed_voxels=changed,
                               is_identical=changed == 0, sides=sides)
    return summary
