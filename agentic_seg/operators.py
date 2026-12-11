"""Label-free operators that enumerate exact geometric options.

Nothing here knows which structure is wanted: the operators turn "voxels inside an
intensity window" into a short list of numbered options (basins or components) and
turn chosen options back into a full-resolution mask. The watershed is the one used
by the maxillary-sinus pipeline (``sinus_vlm.core``), generalised to any intensity
window, working resolution and core size; the basin-merging rule is imported from
there so both stay identical.
"""
from __future__ import annotations

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi


@dataclass
class Grid:
    """The (sub-sampled) lattice the options were enumerated on."""

    stride: np.ndarray
    spacing: np.ndarray
    data: np.ndarray


def cross(shape):
    """6-neighbour structuring element; axes one voxel long (a 2D picture) get no neighbours,
    so erosion of a picture does not treat the empty space above and below as background."""
    structure = ndi.generate_binary_structure(3, 1)
    for axis, length in enumerate(shape):
        if length == 1:
            take = [slice(None)] * 3; take[axis] = [0, 2]
            structure[tuple(take)] = False
    return structure


def make_grid(scan, grid_mm) -> Grid:
    stride = np.maximum(1, np.rint(float(grid_mm) / scan.spacing).astype(int))
    stride[np.array(scan.shape) == 1] = 1          # a picture keeps its one-voxel depth
    return Grid(stride, scan.spacing * stride, scan.data[::stride[0], ::stride[1], ::stride[2]])


def body_envelope(data, spacing, tissue_hu=-300.0, close_mm=4.0):
    """Inside of the body, slice by slice along z: largest tissue region, closed and filled.

    Openings narrower than about ``2 * close_mm`` (nostrils, mouth) are closed, so air
    that is enclosed by the body counts as inside and room air does not.
    """
    from sinus_vlm.core import ball_mm
    envelope = np.zeros(data.shape, dtype=bool)
    disc = ball_mm(close_mm, np.asarray(spacing[:2], dtype=float))
    pad = int(max(disc.shape)) + 1
    for z in range(data.shape[2]):
        labels, count = ndi.label(data[:, :, z] >= tissue_hu)
        if not count:
            continue
        sizes = np.bincount(labels.ravel()); sizes[0] = 0
        body = np.pad(labels == sizes.argmax(), pad)
        body = ndi.binary_closing(body, structure=disc)[pad:-pad, pad:-pad]
        envelope[:, :, z] = ndi.binary_fill_holes(body)
    return envelope


def field_of_view(data):
    """Voxels inside the acquired field: everything except the image's constant padding
    (black outside an ultrasound sector, zero-filled MRI corners, -1000 padding) when that
    padding reaches the image border. Interior voxels of the same value stay."""
    floor = float(data.min())
    pad = np.isclose(data, floor)
    if not pad.any():
        return np.ones(data.shape, bool)
    labels, _ = ndi.label(pad, structure=cross(data.shape))
    border = set()
    for axis in range(data.ndim):
        if data.shape[axis] == 1:
            continue
        for index in (0, data.shape[axis] - 1):
            border.update(np.unique(np.take(labels, index, axis=axis)).tolist())
    border.discard(0)
    outside = np.isin(labels, list(border))
    return ~ndi.binary_dilation(outside, structure=cross(data.shape))


def _side_contact_mm2(components, ident, box, spacing):
    """Area of one component on the four lateral faces of the volume (not top/bottom)."""
    sub = components[box] == ident
    area = 0.0
    for axis, face in ((0, spacing[1] * spacing[2]), (1, spacing[0] * spacing[2])):
        if box[axis].start == 0:
            area += np.take(sub, 0, axis=axis).sum() * face
        if box[axis].stop == components.shape[axis]:
            area += np.take(sub, -1, axis=axis).sum() * face
    return float(area)


def _split_pieces(labels):
    """Give every connected piece its own ID (merged basins can be disconnected)."""
    out = np.zeros(labels.shape, dtype=np.int32); next_id = 0
    for label, box in enumerate(ndi.find_objects(labels), start=1):
        if box is None:
            continue
        pieces, count = ndi.label(labels[box] == label)
        view = out[box]
        for piece in range(1, count + 1):
            next_id += 1
            view[pieces == piece] = next_id
    return out


def _enumerate_split(scan, spec, grid, components):
    """enumerate_options with two-level options (see Proposer.split_min_ml)."""
    p = spec.proposer
    counts = np.bincount(components.ravel())
    voxel_ml = float(np.prod(grid.spacing) / 1000)
    original_boxes = {i: b for i, b in enumerate(ndi.find_objects(components), start=1) if b is not None}
    families = _split_regions(components, counts, grid, spec)

    def describe(ident, mask, box, **extra):
        lo = np.array([s.start for s in box]); hi = np.array([s.stop for s in box])
        center = (np.argwhere(mask).mean(axis=0) + lo) * grid.stride
        return dict(
            id=int(ident), volume_ml=round(float(mask.sum() * voxel_ml), 3),
            center_voxel=center.round(2).tolist(),
            center_ras_mm=nib.affines.apply_affine(scan.affine, center).round(2).tolist(),
            bbox_voxel=np.stack([lo * grid.stride, np.minimum(hi * grid.stride, scan.shape)]).tolist(),
            extent_mm=((hi - lo) * grid.spacing).round(1).tolist(),
            mean_hu=round(float(grid.data[box][mask].mean()), 1),
            touches_z_boundary=bool(lo[2] == 0 or hi[2] == components.shape[2]),
            touches_xy_boundary=bool(np.any(lo[:2] == 0) or np.any(hi[:2] == np.array(components.shape[:2]))),
            operator=p.operator, **extra)

    def acceptable(mask, box, whole=True):
        volume = mask.sum() * voxel_ml
        extent = np.array([s.stop - s.start for s in box]) * grid.spacing
        if volume < p.min_ml or np.any(extent[np.array(components.shape) > 1] < p.min_extent_mm):
            return False
        return volume <= p.max_ml

    def exterior(ident, box):
        return p.exterior == 'side_contact' and _side_contact_mm2(components, ident, box, grid.spacing) > p.max_side_contact_mm2

    candidates, drop = [], []
    next_free = [int(components.max())]       # ids of middle-level candidates (no label of their own)
    for ident, box in original_boxes.items():
        if ident in families:
            labels, rest, nests = families[ident]
            group = labels + ([rest] if rest else [])
            mask = np.isin(components[box], group)
            whole_ok = acceptable(mask, box)
            # side contact of the whole region: any of its labels on the sides
            on_side = p.exterior == 'side_contact' and sum(
                _side_contact_mm2(components, g, box, grid.spacing) for g in group) > p.max_side_contact_mm2
            if on_side:
                drop += group
                continue
            kept_parts, in_nest = [], {m: i for i, g in enumerate(nests) for m in g}
            nest_ids = []
            for g in nests:
                next_free[0] += 1
                nest_ids.append(next_free[0])
            for label in labels:
                sub = components[box] == label
                inner = ndi.find_objects(sub.astype(np.int8))[0]
                part_box = tuple(slice(b.start + i.start, b.start + i.stop) for b, i in zip(box, inner))
                if acceptable(sub[inner], part_box):
                    parent = nest_ids[in_nest[label]] if label in in_nest else int(ident)
                    candidates.append(describe(label, sub[inner], part_box, part_of=parent))
                    if label not in in_nest:
                        kept_parts.append(label)
            for g, nid in zip(nests, nest_ids):
                sub = np.isin(components[box], g)
                inner = ndi.find_objects(sub.astype(np.int8))[0]
                part_box = tuple(slice(b.start + i.start, b.start + i.stop) for b, i in zip(box, inner))
                if acceptable(sub[inner], part_box):
                    kids = [c['id'] for c in candidates if c.get('part_of') == nid]
                    candidates.append(describe(nid, sub[inner], part_box, members=list(g), split_into=kids,
                                               part_of=int(ident)))
                    kept_parts.append(nid)
            if whole_ok:
                candidates.append(describe(ident, mask, box, members=group, split_into=kept_parts))
            elif not kept_parts:
                drop += group
            continue
        mask = components[box] == ident
        if counts[ident] * voxel_ml < p.min_ml:
            continue
        if counts[ident] * voxel_ml > p.max_ml or exterior(ident, box):
            drop.append(ident)
            continue
        if acceptable(mask, box):
            candidates.append(describe(ident, mask, box))
    if drop:
        components[np.isin(components, drop)] = 0
    candidates.sort(key=lambda c: c['volume_ml'], reverse=True)
    candidates = candidates[:p.max_candidates]
    present = {c['id'] for c in candidates}
    for c in candidates:
        if 'split_into' in c:
            c['split_into'] = [i for i in c['split_into'] if i in present]
        if c.get('part_of') not in (None, *present):
            c['part_of'] = None
    return components, candidates, grid


def _basins(foreground, spacing, core_mm, merge_ratio):
    from skimage.segmentation import watershed
    from sinus_vlm.core import _merge_basins
    # The edge of the scan is not a wall: pad with foreground so cut-off cavities keep depth.
    dist = ndi.distance_transform_edt(np.pad(foreground, 1, constant_values=True), sampling=spacing)[1:-1, 1:-1, 1:-1]
    markers, _ = ndi.label(dist >= core_mm)
    basins = watershed(-dist, markers, mask=foreground).astype(np.int32)
    if merge_ratio is not None:
        basins = _merge_basins(basins, dist, merge_ratio)
    return _split_pieces(basins)


def members(candidate):
    """Label values of ``components`` that make up a candidate (a split region: its parts)."""
    return list(candidate.get('members') or [candidate['id']])


def expand(candidates, ids):
    """Label values of the chosen candidate ids."""
    by_id = {c['id']: c for c in candidates}
    out = []
    for i in ids:
        out += members(by_id[i]) if i in by_id else [i]
    return out


def conflicts(candidates):
    """{id: ids that share voxels with it} -- a region and its parts exclude each other."""
    owners = {}
    for c in candidates:
        for m in members(c):
            owners.setdefault(m, set()).add(c['id'])
    out = {c['id']: set() for c in candidates}
    for ids in owners.values():
        for i in ids:
            out[i] |= ids - {i}
    return out


def _split_regions(components, counts, grid, spec):
    """Cut every region of at least split_min_ml into finer parts: {region: (part labels, rest label)}.

    The region's voxels are relabelled: each part gets a new label, voxels in no part get one
    more label that belongs to the region only, so the region is still the union of its labels.
    """
    import dataclasses
    p = spec.proposer
    voxel_ml = float(np.prod(grid.spacing) / 1000)
    core = p.split_core_mm or 1.6 * p.core_mm
    window = dataclasses.replace(spec.window, low=p.split_window[0], high=p.split_window[1]) if p.split_window else None
    families, next_id = {}, int(components.max())
    for ident, box in enumerate(ndi.find_objects(components), start=1):
        if box is None or counts[ident] * voxel_ml < p.split_min_ml:
            continue
        region = components[box] == ident
        inner = region & window.mask(grid.data[box]) if window is not None else region
        parts = _basins(inner, grid.spacing, core, None)
        # What the stricter window left out is cut into its connected pieces: e.g. the lung
        # around an airway taken out with a pure-air window.
        rest_region = region & (parts == 0)
        outer, n_outer = ndi.label(rest_region)
        offset = int(parts.max())
        parts = np.where(outer > 0, outer + offset, parts)
        nested = []                     # (piece value, sub-basin values): a third level
        if p.split_rest_core_mm is not None:       # e.g. both lungs that touch at the anterior junction
            for k in range(1, n_outer + 1):
                piece = outer == k
                if piece.sum() * voxel_ml < p.split_min_ml:
                    continue
                sub = _basins(piece, grid.spacing, p.split_rest_core_mm, None)
                n = np.bincount(sub.ravel())
                # only sizeable pieces at this level (a fifth of split_min_ml); the small ones stay in the piece
                big = [j for j in range(1, len(n)) if n[j] * voxel_ml >= max(p.min_ml, p.split_min_ml / 5)]
                if len(big) < 2:
                    continue
                values = []
                for j in big:
                    offset2 = int(parts.max()) + 1
                    parts[sub == j] = offset2
                    values.append(offset2)
                if (parts == k + offset).any():       # the small pieces left over still belong to this piece
                    values.append(k + offset)
                nested.append(values)
        sizes = np.bincount(parts.ravel())
        keep = [k for k in range(1, len(sizes)) if sizes[k] * voxel_ml >= p.min_ml]
        if len(keep) < 2:
            continue
        view = components[box]
        labels = []
        for k in keep:
            next_id += 1
            view[parts == k] = next_id
            labels.append(next_id)
        rest = region & ~np.isin(parts, keep)
        rest_label = None
        if rest.any():
            next_id += 1
            view[rest] = next_id
            rest_label = next_id
        value_to_label = dict(zip(keep, labels))
        groups = [[value_to_label[v] for v in values if v in value_to_label] for values in nested]
        families[ident] = (labels, rest_label, [g for g in groups if len(g) >= 2])
    return families


def enumerate_options(scan, spec):
    """(components, candidates, grid): the numbered options of one task on one scan.

    ``components`` is an int32 label array on the grid; each candidate is a dict with
    ``id``, ``volume_ml``, ``center_voxel`` (full-resolution index), ``center_ras_mm``,
    ``bbox_voxel`` (full-resolution), ``extent_mm``, ``mean_hu`` and
    ``touches_z_boundary``. Identity is not inferred here.
    """
    p = spec.proposer
    grid = make_grid(scan, p.grid_mm)
    foreground = spec.window.mask(grid.data)
    if p.exterior == 'envelope':
        foreground &= body_envelope(grid.data, grid.spacing, p.envelope_tissue_hu, p.envelope_close_mm)
    elif p.exterior == 'field_of_view':
        foreground &= field_of_view(grid.data)
    if p.operator == 'basins':
        components = _basins(foreground, grid.spacing, p.core_mm, p.merge_ratio)
    else:
        components = ndi.label(foreground)[0].astype(np.int32)
    if p.split_min_ml is not None:
        return _enumerate_split(scan, spec, grid, components)
    counts = np.bincount(components.ravel())
    voxel_ml = float(np.prod(grid.spacing) / 1000)
    means = ndi.mean(grid.data, components, index=np.arange(len(counts))) if len(counts) > 1 else []
    candidates, outside = [], []
    for ident, box in enumerate(ndi.find_objects(components), start=1):
        if box is None or counts[ident] * voxel_ml < p.min_ml:
            continue
        lo = np.array([s.start for s in box]); hi = np.array([s.stop for s in box])
        extent = (hi - lo) * grid.spacing
        # Too large, or lying on the sides of the volume: material outside the body, not an option.
        if counts[ident] * voxel_ml > p.max_ml or (p.exterior == 'side_contact' and
                _side_contact_mm2(components, ident, box, grid.spacing) > p.max_side_contact_mm2):
            outside.append(ident)
            continue
        if np.any(extent[np.array(components.shape) > 1] < p.min_extent_mm):   # a picture has no depth
            continue
        center = (np.argwhere(components[box] == ident).mean(axis=0) + lo) * grid.stride
        candidates.append(dict(
            id=int(ident), volume_ml=round(float(counts[ident] * voxel_ml), 3),
            center_voxel=center.round(2).tolist(),
            center_ras_mm=nib.affines.apply_affine(scan.affine, center).round(2).tolist(),
            bbox_voxel=np.stack([lo * grid.stride, np.minimum(hi * grid.stride, scan.shape)]).tolist(),
            extent_mm=extent.round(1).tolist(), mean_hu=round(float(means[ident]), 1),
            touches_z_boundary=bool(lo[2] == 0 or hi[2] == components.shape[2]),
            touches_xy_boundary=bool(np.any(lo[:2] == 0) or np.any(hi[:2] == np.array(components.shape[:2]))),
            operator=p.operator))
    if outside:
        # As in the sinus pipeline: rejected exterior regions own no voxels, so a chosen
        # option may recover its boundary voxels next to them.
        components[np.isin(components, outside)] = 0
    candidates.sort(key=lambda c: c['volume_ml'], reverse=True)
    return components, candidates[:p.max_candidates], grid


def materialise(scan, grid, components, candidates, ids, window, edge_trim_hu=None, largest_only=True):
    """Full-resolution mask of the chosen options: (slices, boolean region inside them).

    Voxels lost to the coarser grid are recovered by one dilation inside the window,
    never into another option; ``edge_trim_hu`` removes partial-volume surface voxels.
    """
    by_id = {c['id']: c for c in candidates}
    boxes = np.array([by_id[i]['bbox_voxel'] for i in ids])
    pad = np.ceil(3.0 / scan.spacing).astype(int)
    lo = np.maximum(0, boxes[:, 0].min(axis=0) - pad)
    hi = np.minimum(scan.shape, boxes[:, 1].max(axis=0) + pad)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    coords = [np.minimum(np.arange(a, b) // st, components.shape[k] - 1)
              for k, (a, b, st) in enumerate(zip(lo, hi, grid.stride))]
    upsampled = components[np.ix_(*coords)]
    inside = window.mask(scan.data[sl])
    own = np.isin(upsampled, expand(candidates, ids))
    region = own & inside
    region |= ndi.binary_dilation(region) & inside & ((upsampled == 0) | own)
    if edge_trim_hu is not None and window.polarity in ('dark', 'bright'):
        surface = region & ~ndi.binary_erosion(region, structure=cross(region.shape))
        values = scan.data[sl]
        region &= ~(surface & ((values > edge_trim_hu) if window.polarity == 'dark' else (values < edge_trim_hu)))
    if largest_only:
        labels, count = ndi.label(region)
        if count > 1:
            sizes = np.bincount(labels.ravel()); sizes[0] = 0
            region = labels == sizes.argmax()
    return sl, region


def thin_trim_options(mask, spacing, trim):
    """Nested 'remove the thin parts' options for one boolean mask.

    Returns (slices, options); each option is dict(radius_mm, mask, removed_fraction)
    with ``mask`` inside ``slices``. Options are nested (each is a subset of the one
    before), only remove voxels and stop before ``trim.max_remove_fraction``.
    """
    where = np.argwhere(mask)
    if not len(where):
        return (slice(0, 0),) * 3, []
    pad = np.ceil((max(trim.radii_mm) + trim.shell_mm + 1) / np.asarray(spacing)).astype(int)
    lo = np.maximum(0, where.min(axis=0) - pad); hi = np.minimum(mask.shape, where.max(axis=0) + 1 + pad)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    region = np.pad(mask[sl], 1)          # a mask on the scan edge still has a wall there
    depth = ndi.distance_transform_edt(region, sampling=spacing)
    deepest = np.unravel_index(int(depth.argmax()), depth.shape)
    total = int(region.sum()); previous = region; options = []
    for radius in trim.radii_mm:
        cores, _ = ndi.label(depth >= radius)
        if not cores[deepest]:
            break
        lumen = cores == cores[deepest]
        grown = region & (ndi.distance_transform_edt(~lumen, sampling=spacing) <= radius + trim.shell_mm)
        pieces, _ = ndi.label(grown)
        grown = (pieces == pieces[deepest]) & previous
        removed = 1.0 - grown.sum() / total
        if removed > trim.max_remove_fraction:
            break
        options.append(dict(radius_mm=float(radius), mask=grown[1:-1, 1:-1, 1:-1],
                            removed_fraction=round(float(removed), 4)))
        previous = grown
    return sl, options


# ---- operators for targets that are not a basin: residual regions, bulbous parts, splits ----

def residual_region(scan, window, exclude=(), margin_voxels=2, envelope=True, tissue_hu=-300.0, close_mm=4.0):
    """Window material inside the body that does not belong to already segmented structures.

    ``exclude`` are boolean masks of anchors (results of other tasks); each is grown by
    ``margin_voxels`` so its partial-volume rim is not left behind.
    """
    region = window.mask(scan.data)
    if envelope:
        region &= body_envelope(scan.data, scan.spacing, tissue_hu, close_mm)
    for mask in exclude:
        region &= ~(ndi.binary_dilation(mask, iterations=margin_voxels) if margin_voxels else mask)
    return region


def describe_components(components, scan, operator, min_ml=0.0, max_candidates=24):
    """Candidate dicts (same fields as ``enumerate_options``) for a full-resolution label array."""
    counts = np.bincount(components.ravel())
    means = ndi.mean(scan.data, components, index=np.arange(len(counts))) if len(counts) > 1 else []
    candidates = []
    for ident, box in enumerate(ndi.find_objects(components), start=1):
        if box is None or counts[ident] * scan.voxel_ml < min_ml:
            continue
        lo = np.array([s.start for s in box]); hi = np.array([s.stop for s in box])
        center = np.argwhere(components[box] == ident).mean(axis=0) + lo
        candidates.append(dict(
            id=int(ident), volume_ml=round(float(counts[ident] * scan.voxel_ml), 3),
            center_voxel=center.round(2).tolist(),
            center_ras_mm=nib.affines.apply_affine(scan.affine, center).round(2).tolist(),
            bbox_voxel=np.stack([lo, hi]).tolist(), extent_mm=((hi - lo) * scan.spacing).round(1).tolist(),
            mean_hu=round(float(means[ident]), 1),
            touches_z_boundary=bool(lo[2] == 0 or hi[2] == components.shape[2]),
            touches_xy_boundary=bool(np.any(lo[:2] == 0) or np.any(hi[:2] == np.array(components.shape[:2]))),
            operator=operator))
    candidates.sort(key=lambda c: c['volume_ml'], reverse=True)
    return candidates[:max_candidates]


def blobs(region, scan, radius_mm, shell_mm=1.5, min_ml=0.05, max_candidates=24):
    """Bulbous parts of a region: (components, candidates).

    A blob is what survives a morphological opening of radius ``radius_mm``, grown back
    by ``radius_mm + shell_mm`` inside the region. Thin passages are in no blob, so a
    cell that hangs on a passage through a narrow opening becomes an option of its own
    while the passage stays untouched.
    """
    spacing = scan.spacing
    depth = ndi.distance_transform_edt(region, sampling=spacing)
    cores, _ = ndi.label(depth >= radius_mm)
    components = np.zeros(region.shape, dtype=np.int32)
    pad = np.ceil((radius_mm + shell_mm + 1) / spacing).astype(int)
    sizes = np.bincount(cores.ravel())
    next_id = 0
    boxes = ndi.find_objects(cores)
    for label in np.argsort(-sizes[1:]) + 1:                       # large cores claim their voxels first
        box = boxes[int(label) - 1]
        if box is None or sizes[label] * scan.voxel_ml < 0.02:
            continue
        sl = tuple(slice(max(0, s.start - p), min(n, s.stop + p)) for s, p, n in zip(box, pad, region.shape))
        core = cores[sl] == label
        grown = region[sl] & (ndi.distance_transform_edt(~core, sampling=spacing) <= radius_mm + shell_mm)
        view = components[sl]
        next_id += 1
        view[grown & (view == 0)] = next_id
    return components, describe_components(components, scan, 'blobs', min_ml, max_candidates)


def split_by_seeds(mask, seeds):
    """Give every voxel of ``mask`` the label of the seed it reaches first through the mask."""
    from skimage.segmentation import watershed
    return watershed(np.zeros(mask.shape, dtype=np.uint8), seeds, mask=mask)


def largest_component(mask):
    labels, count = ndi.label(mask)
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    return labels == sizes.argmax()
