from dataclasses import dataclass
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi


# Boundary recovery after the candidate opening (mm). Air voxels within this
# distance of a selected core are restored; larger values leak through ostia.
RECOVERY_SHELL_MM = 2.0

CANDIDATE_METHODS = ('watershed', 'opening')
# Watershed candidates (default). Validated on NasalSeg (see VALIDATION.md):
# cores are air at least WS_CORE_MM from any wall; every air voxel joins its
# nearest core along the distance ridge, so narrow necks (ostia, nasal-ethmoid
# connections) separate cavities without eroding sinus walls. Adjacent basins
# whose connecting neck is at least WS_MERGE_RATIO of the smaller basin's depth
# are one cavity and are merged back.
WS_CORE_MM = 4.0
WS_MERGE_RATIO = 0.8
# Exterior air is recognised by its large contact with the volume's side faces,
# not by a per-slice head envelope (which fails on cropped scans).
WS_MAX_SIDE_CONTACT_MM2 = 100.0
# Partial-volume trim: mask surface voxels brighter than this (wall blur) are
# removed after recovery. Only applies to watershed candidates.
WS_EDGE_TRIM_HU = -500.0
# Rescue split of exterior-connected basins: every distance peak at least this
# much (mm) above its saddle seeds its own basin.
RESCUE_PEAK_MM = 1.0
AUTO_OFFSET_AIR_HU = -300.0
# Candidates mostly made of uniform minimum-value voxels (defacing boxes) are dropped.
SYNTHETIC_FLAT_MAX = 0.4
SYNTHETIC_FLAT_REFERENCE = 0.2   # above this the scan's own air is flat: rule not applicable


@dataclass
class Volume:
    original: object
    canonical: object
    data: np.ndarray
    spacing: np.ndarray
    stride: np.ndarray
    small: np.ndarray
    auto_offset: float = 0.0     # intensity shift applied automatically (0 = none)


def load_volume(path, intensity_offset=0):
    from .ct_io import load_image
    original = load_image(path)  # NIfTI, or NRRD converted to an equivalent RAS NIfTI
    if len(original.shape) == 4 and original.shape[3] == 1:
        original = nib.Nifti1Image(np.asanyarray(original.dataobj)[..., 0],
                                  original.affine, original.header)
    if len(original.shape) != 3:
        raise ValueError("Expected a 3D CT or singleton 4D NIfTI.")
    if not np.isfinite(original.affine).all() or abs(np.linalg.det(original.affine[:3,:3])) < 1e-9:
        raise ValueError("Invalid spatial affine.")
    unit = original.header.get_xyzt_units()[0]
    if unit != 'mm':
        raise ValueError(f"Spatial units must explicitly be mm; found {unit!r}.")
    canonical = nib.as_closest_canonical(original)
    data = canonical.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("CT contains NaN or Inf.")
    if not np.isfinite(intensity_offset):
        raise ValueError('Intensity offset must be finite.')
    data += float(intensity_offset)
    auto_offset = 0.0
    if float(intensity_offset) == 0.0:
        auto_offset = detect_shifted_intensity(data)
        data += auto_offset
    spacing = nib.affines.voxel_sizes(canonical.affine)
    stride = np.maximum(1, np.rint(1.0 / spacing).astype(int))
    return Volume(original, canonical, data, spacing, stride,
                  data[::stride[0], ::stride[1], ::stride[2]], auto_offset)


def detect_shifted_intensity(data):
    """Offset to add when a CT is stored with air near 0 instead of -1000 HU; else 0.

    Deliberately narrow: applies only when the volume contains NO air-like values at
    all (nothing below -300) and its darkest region sits near 0, i.e. the classic
    +1000 (or +1024) storage shift of phantom/exported data. Scans with padding
    values (-2048, -3024) or real HU are never touched.
    """
    sample = data[::4, ::4, ::2]
    if float((sample < AUTO_OFFSET_AIR_HU).mean()) >= 0.001:
        return 0.0
    air = float(np.percentile(sample, 1))
    if not -150 <= air <= 150:
        return 0.0
    return -1024.0 if abs(air - 24) < abs(air) and air > 12 else -1000.0


def ball_mm(radius, spacing):
    widths = np.maximum(1, np.ceil(radius / spacing).astype(int))
    grids = np.ogrid[tuple(slice(-w, w+1) for w in widths)]
    return sum((g*s)**2 for g,s in zip(grids,spacing)) <= radius**2 + 1e-8


def _merge_basins(labels, dist, ratio):
    """Union adjacent basins whose shared neck is wide relative to their depth."""
    n = int(labels.max())
    if n < 2:
        return labels
    peak = np.asarray(ndi.maximum(dist, labels, index=np.arange(n + 1)), dtype=float)
    peak[0] = 0
    keys, values = [], []
    for axis in range(3):
        a = np.moveaxis(labels, axis, 0); d = np.moveaxis(dist, axis, 0)
        first, second = a[:-1], a[1:]
        touching = (first > 0) & (second > 0) & (first != second)
        if not touching.any():
            continue
        low = np.minimum(first[touching], second[touching]).astype(np.int64)
        high = np.maximum(first[touching], second[touching]).astype(np.int64)
        keys.append(low * (n + 1) + high)
        values.append(np.minimum(d[:-1][touching], d[1:][touching]))
    if not keys:
        return labels
    keys = np.concatenate(keys); values = np.concatenate(values)
    order = np.argsort(keys, kind='stable'); keys = keys[order]; values = values[order]
    unique, start = np.unique(keys, return_index=True)
    saddle = np.maximum.reduceat(values, start)
    parent = np.arange(n + 1)

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    depth = peak.copy()
    for index in np.argsort(-saddle, kind='stable'):
        a, b = root(int(unique[index] // (n + 1))), root(int(unique[index] % (n + 1)))
        if a != b and saddle[index] >= ratio * min(depth[a], depth[b]):
            parent[b] = a; depth[a] = max(depth[a], depth[b])
    roots = np.array([root(i) for i in range(n + 1)]); roots[0] = 0
    return roots[labels]


def _watershed_components(v, threshold):
    from skimage.segmentation import watershed
    spacing = v.spacing * v.stride
    air = (v.small >= -1200) & (v.small < threshold)
    # The scan/crop edge is not a wall: pad with air so edge-truncated cavities keep depth.
    dist = ndi.distance_transform_edt(np.pad(air, 1, constant_values=True), sampling=spacing)[1:-1, 1:-1, 1:-1]
    markers, _ = ndi.label(dist >= WS_CORE_MM)
    basins = _merge_basins(watershed(-dist, markers, mask=air), dist, WS_MERGE_RATIO)
    # Give disconnected pieces of a merged basin their own IDs.
    components = np.zeros(basins.shape, dtype=np.int32); next_id = 0
    for label, box in enumerate(ndi.find_objects(basins), start=1):
        if box is None:
            continue
        pieces, count = ndi.label(basins[box] == label)
        view = components[box]
        for piece in range(1, count + 1):
            next_id += 1
            view[pieces == piece] = next_id
    return components


def _side_contact_mm2(components, ident, box, spacing):
    sub = components[box] == ident
    lo = [s.start for s in box]; hi = [s.stop for s in box]; area = 0.0
    for axis, face in ((0, spacing[1] * spacing[2]), (1, spacing[0] * spacing[2])):
        if lo[axis] == 0:
            area += np.take(sub, 0, axis=axis).sum() * face
        if hi[axis] == components.shape[axis]:
            area += np.take(sub, -1, axis=axis).sum() * face
    return float(area)


def propose(v, threshold=-300, opening_mm=3.0, method='watershed'):
    """Air-cavity candidates at ~1 mm; semantic identity is not inferred here.

    ``method='watershed'`` (default) separates cavities at narrow necks without
    eroding them; ``'opening'`` is the original morphological-opening method,
    kept to reproduce earlier results (``opening_mm`` only applies to it).
    """
    if method not in CANDIDATE_METHODS:
        raise ValueError('Unknown candidate method.')
    if method == 'watershed':
        spacing = v.spacing * v.stride
        components = _watershed_components(v, threshold)
        counts = np.bincount(components.ravel())
        voxel_ml = np.prod(spacing) / 1000
        candidates = []
        for ident, box in enumerate(ndi.find_objects(components), start=1):
            if box is None or not 0.3 <= counts[ident]*voxel_ml <= 60:
                continue
            lo = np.array([s.start for s in box]); hi = np.array([s.stop for s in box])
            if np.any((hi-lo)*spacing < 4) or _side_contact_mm2(components, ident, box, spacing) > WS_MAX_SIDE_CONTACT_MM2:
                continue
            points = np.argwhere(components[box] == ident) + lo
            center = points.mean(axis=0) * v.stride
            candidates.append(dict(id=ident, volume_ml=round(float(counts[ident]*voxel_ml),3),
                center_voxel=center.round(2).tolist(),
                center_ras_mm=nib.affines.apply_affine(v.canonical.affine,center).round(2).tolist(),
                bbox_voxel=np.stack([lo*v.stride,np.minimum(hi*v.stride,v.data.shape)]).tolist(),
                touches_z_boundary=bool(lo[2]==0 or hi[2]==components.shape[2]), method='watershed'))
        # Rescue: a sinus can share a basin with exterior air (e.g. a defaced/cropped
        # face opening into the orbit floor, or a wide nasal path to the nostrils).
        # Re-split those rejected basins at every distance peak, drop the pieces that
        # reach the volume sides and offer the enclosed pieces as extra candidates.
        rejected = [ident for ident, box in enumerate(ndi.find_objects(components), start=1)
                    if box is not None and ident not in {c['id'] for c in candidates}
                    and (counts[ident]*voxel_ml > 60 or _side_contact_mm2(components, ident, box, spacing) > WS_MAX_SIDE_CONTACT_MM2)]
        if rejected:
            rescued = _rescue_candidates(v, threshold, components, rejected)
            if rescued:
                # Defacing / padding blocks: uniform minimum-value regions are not anatomy
                # (real air carries noise). Only judged against this scan's own enclosed
                # cavities, so fully clipped or synthetic air is not penalised.
                flat = ndi.binary_erosion(v.data == v.data.min(), iterations=2)[::v.stride[0], ::v.stride[1], ::v.stride[2]]
                normal = np.isin(components, [c['id'] for c in candidates])
                reference = float(flat[normal].mean()) if normal.any() else 1.0
                candidates += [c for c in rescued if reference >= SYNTHETIC_FLAT_REFERENCE
                               or float(flat[components == c['id']].mean()) <= SYNTHETIC_FLAT_MAX]
        candidates.sort(key=lambda c:c['volume_ml'], reverse=True)
        return components, candidates[:24]
    return _propose_opening(v, threshold, opening_mm)


def _rescue_candidates(v, threshold, components, rejected):
    """Enclosed cavities split out of exterior-connected basins (modifies ``components``)."""
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    spacing = v.spacing * v.stride
    air = (v.small >= -1200) & (v.small < threshold)
    dist = ndi.distance_transform_edt(np.pad(air, 1, constant_values=True), sampling=spacing)[1:-1, 1:-1, 1:-1]
    region = np.isin(components, rejected)
    peaks = h_maxima(np.where(region, dist, 0), RESCUE_PEAK_MM) & region & (dist >= WS_CORE_MM)
    markers, count = ndi.label(peaks)
    if not count:
        return []
    raw = watershed(-dist, markers, mask=region)
    exterior = set()
    for axis in (0, 1):
        for face in (np.take(raw, 0, axis=axis), np.take(raw, -1, axis=axis)):
            exterior |= set(np.unique(face).tolist())
    exterior.discard(0)
    # Merge with the usual neck rule first: a pocket that opens widely to the
    # outside (e.g. a defacing hole) joins an exterior basin and is dropped; a
    # cavity behind a narrow neck stays separate.
    merged = _merge_basins(raw.astype(np.int32), dist, WS_MERGE_RATIO)
    outside = set(np.unique(merged[np.isin(raw, list(exterior))]).tolist()) - {0}
    merged[np.isin(merged, list(outside))] = 0
    components[region] = 0
    next_id = int(components.max())
    voxel_ml = np.prod(spacing) / 1000
    candidates = []
    for label in (int(x) for x in np.unique(merged) if x):
        pieces, k = ndi.label(merged == label)
        for piece in range(1, k + 1):
            where = pieces == piece
            size = int(where.sum())
            if not 0.3 <= size * voxel_ml <= 60:
                continue
            next_id += 1
            components[where] = next_id
            points = np.argwhere(where)
            lo = points.min(axis=0); hi = points.max(axis=0) + 1
            if np.any((hi - lo) * spacing < 4):
                components[where] = 0
                continue
            center = points.mean(axis=0) * v.stride
            candidates.append(dict(id=next_id, volume_ml=round(float(size*voxel_ml), 3),
                center_voxel=center.round(2).tolist(),
                center_ras_mm=nib.affines.apply_affine(v.canonical.affine, center).round(2).tolist(),
                bbox_voxel=np.stack([lo*v.stride, np.minimum(hi*v.stride, v.data.shape)]).tolist(),
                touches_z_boundary=bool(lo[2] == 0 or hi[2] == components.shape[2]), method='watershed',
                rescued=True))
    return candidates


def _propose_opening(v, threshold=-300, opening_mm=3.0):
    """Original method: connected air cores after a morphological opening."""
    spacing = v.spacing * v.stride
    air = (v.small >= -1200) & (v.small < threshold)
    # Suppress exterior air before 3D connectivity, including open nasal passages.
    # Slice-wise tissue envelope avoids rejecting all truncated cavities as background.
    envelope=np.zeros(air.shape,dtype=bool)
    structure=ball_mm(3.0,spacing[:2])
    for z in range(air.shape[2]):
        tissue=v.small[:,:,z]>=threshold
        labels,n=ndi.label(tissue)
        if not n:
            continue
        sizes=np.bincount(labels.ravel());sizes[0]=0
        head=labels==sizes.argmax()
        head=ndi.binary_closing(head,structure=structure)
        envelope[:,:,z]=ndi.binary_fill_holes(head)
    air &= envelope
    if opening_mm > 0:
        air = ndi.binary_opening(air, structure=ball_mm(opening_mm, spacing))
    components, _ = ndi.label(air)
    counts = np.bincount(components.ravel())
    candidates = []
    voxel_ml = np.prod(spacing) / 1000
    for ident, box in enumerate(ndi.find_objects(components), start=1):
        if box is None or not 0.3 <= counts[ident]*voxel_ml <= 60:
            continue
        lo = np.array([s.start for s in box]); hi = np.array([s.stop for s in box])
        # Allow inferior/superior truncation, reject side-connected background.
        if np.any(lo[:2] == 0) or np.any(hi[:2] == np.array(air.shape[:2])):
            continue
        if np.any((hi-lo)*spacing < 4):
            continue
        points = np.argwhere(components[box] == ident) + lo
        center = points.mean(axis=0) * v.stride
        candidates.append(dict(id=ident, volume_ml=round(float(counts[ident]*voxel_ml),3),
            center_voxel=center.round(2).tolist(),
            center_ras_mm=nib.affines.apply_affine(v.canonical.affine,center).round(2).tolist(),
            bbox_voxel=np.stack([lo*v.stride,np.minimum(hi*v.stride,v.data.shape)]).tolist(),
            touches_z_boundary=bool(lo[2]==0 or hi[2]==air.shape[2])))
    candidates.sort(key=lambda c:c['volume_ml'], reverse=True)
    return components, candidates[:24]


def validate_selection(payload, candidates):
    if not isinstance(payload, dict) or not isinstance(payload.get('selections'),list):
        raise ValueError('Expected JSON object with selections list.')
    available = {c['id'] for c in candidates}; ids=set(); sides=set()
    cleaned=[]
    for s in payload['selections']:
        if not isinstance(s,dict):
            raise ValueError('Each selection must be an object.')
        ident=s.get('candidate_id'); side=s.get('side'); confidence=s.get('confidence')
        if type(ident) is not int or ident not in available or ident in ids:
            raise ValueError('Unknown, non-integer or duplicate candidate ID.')
        if side not in ('left','right') or side in sides:
            raise ValueError('Each patient side can be selected once.')
        if confidence is not None and (type(confidence) not in (int,float) or not np.isfinite(confidence) or not 0<=confidence<=1):
            raise ValueError('Confidence must be null or finite in [0,1].')
        ids.add(ident);sides.add(side)
        row=dict(side=side,candidate_id=ident,confidence=confidence,reason=str(s.get('reason','')))
        extends=s.get('extends_into')
        if isinstance(extends,list) and extends:
            row['extends_into']=[str(x)[:40] for x in extends[:6]]
        if s.get('source')=='anatomical_completion':
            row['source']='anatomical_completion'
        if s.get('second_look') in ('changed','disagreement'):
            row['second_look']=s['second_look']
            if type(s.get('first_choice')) is int: row['first_choice']=s['first_choice']
        if s.get('review_flag')=='reviewer_did_not_confirm':
            row['review_flag']='reviewer_did_not_confirm'
        cleaned.append(row)
    return cleaned


def _segment_basin(v, components, c, threshold):
    """Full-resolution air of one watershed basin, plus one voxel of boundary."""
    lo,hi=np.array(c['bbox_voxel']); pad=np.ceil(3/v.spacing).astype(int)
    lo=np.maximum(0,lo-pad);hi=np.minimum(v.data.shape,hi+pad)
    sl=tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))
    coords=[np.minimum(np.arange(a,b)//st,components.shape[k]-1)
            for k,(a,b,st) in enumerate(zip(lo,hi,v.stride))]
    upsampled=components[np.ix_(*coords)]
    air=(v.data[sl]>=-1200)&(v.data[sl]<threshold)
    region=(upsampled==c['id'])&air
    # Recover boundary voxels lost to the ~1 mm candidate grid, never another basin's.
    region|=ndi.binary_dilation(region)&air&((upsampled==0)|(upsampled==c['id']))
    if WS_EDGE_TRIM_HU < threshold:
        surface=region&~ndi.binary_erosion(region,structure=ndi.generate_binary_structure(3,1))
        region&=~(surface&(v.data[sl]>WS_EDGE_TRIM_HU))
    labels,n=ndi.label(region)
    if n:
        sizes=np.bincount(labels.ravel());sizes[0]=0
        region=labels==sizes.argmax()
    return sl,region


def segment(v, components, candidates, selections, threshold=-300):
    """Recover selected core boundaries without reconnecting adjacent cavities."""
    mask=np.zeros(v.data.shape,dtype=np.uint8)
    by_id={c['id']:c for c in candidates}
    for s in selections:
        c=by_id[s['candidate_id']]
        if c.get('method')=='watershed':
            sl,region=_segment_basin(v,components,c,threshold)
            label=1 if s['side']=='left' else 2
            mask[sl][region & (mask[sl]==0)]=label
            continue
        lo,hi=np.array(c['bbox_voxel']); pad=np.ceil(max(3,RECOVERY_SHELL_MM+1)/v.spacing).astype(int)
        lo=np.maximum(0,lo-pad);hi=np.minimum(v.data.shape,hi+pad)
        sl=tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))
        coords=[np.minimum(np.arange(a,b)//st,components.shape[k]-1)
                for k,(a,b,st) in enumerate(zip(lo,hi,v.stride))]
        core=components[np.ix_(*coords)]==s['candidate_id']
        air=(v.data[sl]>=-1200)&(v.data[sl]<threshold)
        # A 2mm shell recovers the opened boundary but limits leakage via ostia.
        dist=ndi.distance_transform_edt(~core,sampling=v.spacing)
        recovered=core | ((dist<=RECOVERY_SHELL_MM)&air)
        recovered &= air
        labels,n=ndi.label(recovered)
        if n:
            sizes=np.bincount(labels.ravel());sizes[0]=0
            recovered=labels==sizes.argmax()
        # Air-space target: do not fill dense tissue, bone, or fluid.
        label=1 if s['side']=='left' else 2
        mask[sl][recovered & (mask[sl]==0)]=label
    return mask


def native_array(v, mask):
    """Canonical (RAS) mask -> the input file's own voxel order."""
    transform=nib.orientations.ornt_transform(
        nib.orientations.io_orientation(v.canonical.affine),
        nib.orientations.io_orientation(v.original.affine))
    return nib.orientations.apply_orientation(mask,transform).astype(np.uint8)


def save_native_mask(v, mask, path):
    native=native_array(v, mask)
    header=v.original.header.copy();header.set_data_dtype(np.uint8)
    header.set_slope_inter(1,0)
    out=nib.Nifti1Image(native,v.original.affine,header)
    # Preserve coded transforms and make the label scaling explicit.
    for kind in ('qform','sform'):
        matrix,code=getattr(v.original,'get_'+kind)(coded=True)
        getattr(out,'set_'+kind)(matrix,int(code))
    nib.save(out,str(path))
    return native
