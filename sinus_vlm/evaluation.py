"""Accuracy against ground-truth labels (Dice, IoU, HD95, ASSD, volume error).

Predictions use this project's convention: label 1 = patient LEFT, 2 = patient
RIGHT maxillary sinus air space. Ground truth may use any two label values; by
default the patient side of each GT label is derived from its physical centroid
in the CT's world coordinates (RAS: smaller x = patient left), so dataset naming
conventions (image-left vs patient-left) cannot silently swap sides.

Comparison happens voxel-by-voxel in the CT's native grid. A label file whose
header geometry disagrees with the CT (common in exported datasets) is accepted
only when its array shape matches; the mismatch and an intensity-based alignment
check are recorded with every result.
"""
from dataclasses import dataclass, field
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from .ct_io import load_image

PRED_LABELS = {'left': 1, 'right': 2}
SIDES = ('left', 'right')
SMALL_GT_ML = 1.0


@dataclass
class GroundTruth:
    """Boolean patient-side masks in the CT's native voxel grid."""

    masks: dict = field(repr=False)
    spacing: np.ndarray
    affine: np.ndarray = field(repr=False)
    label_values: dict
    checks: dict

    @property
    def voxel_ml(self):
        return float(abs(np.linalg.det(self.affine[:3, :3])) / 1000)


def parse_label_spec(text):
    """'1,2' (auto sides) or 'left=2,right=1' (explicit patient sides)."""
    if text is None or str(text).strip() == '':
        return (1, 2), None
    parts = [p.strip() for p in str(text).split(',') if p.strip()]
    if all('=' in p for p in parts):
        sides = {}
        for part in parts:
            side, _, value = part.partition('=')
            side = side.strip().lower()
            if side not in SIDES or side in sides:
                raise ValueError('真值标签需写成 left=<值>,right=<值>。')
            sides[side] = int(value)
        if set(sides) != set(SIDES):
            raise ValueError('真值标签需同时给出 left 和 right。')
        return (sides['left'], sides['right']), sides
    values = tuple(int(p) for p in parts)
    if len(values) != 2 or values[0] == values[1] or min(values) <= 0:
        raise ValueError('真值标签需为两个不同的正整数，例如 1,2。')
    return values, None


def load_ground_truth(label_path, ct_path, *, labels='1,2', threshold=-300, intensity_offset=0):
    """Load GT maxillary labels aligned to the CT grid and assign patient sides."""
    values, explicit = parse_label_spec(labels)
    ct = load_image(ct_path)
    gt = load_image(label_path)
    ct_shape = ct.shape[:3]
    gt_data = np.asanyarray(gt.dataobj)
    if gt_data.ndim == 4 and gt_data.shape[3] == 1:
        gt_data = gt_data[..., 0]
    if gt_data.shape != ct_shape:
        raise ValueError(f'真值标签尺寸 {gt_data.shape} 与 CT 尺寸 {ct_shape} 不一致。')
    gt_data = np.rint(gt_data).astype(np.int32)
    geometry_match = bool(np.allclose(gt.affine, ct.affine, rtol=0, atol=1e-3))
    present = sorted(int(v) for v in np.unique(gt_data) if v)
    masks_by_value = {v: gt_data == v for v in values}
    if explicit:
        sides = explicit
        side_rule = 'explicit'
    else:
        centroids = {}
        for value, mask in masks_by_value.items():
            if mask.any():
                centroids[value] = nib.affines.apply_affine(ct.affine, np.argwhere(mask).mean(axis=0))[0]
        if len(centroids) == 2:
            first, second = sorted(centroids, key=lambda v: centroids[v])  # smaller RAS x = patient left
            sides = {'left': first, 'right': second}
            side_rule = 'centroid_ras_x'
        else:
            sides = {'left': values[0], 'right': values[1]}
            side_rule = 'fallback_order_one_label_empty'
    masks = {side: masks_by_value[sides[side]] for side in SIDES}
    ct_data = np.asanyarray(ct.dataobj).astype(np.float32) + float(intensity_offset)
    union = masks['left'] | masks['right']
    air_fraction = float((ct_data[union] < threshold).mean()) if union.any() else None
    spacing = nib.affines.voxel_sizes(ct.affine)
    checks = dict(label_geometry_matches_ct=geometry_match, labels_present=present,
                  side_rule=side_rule, gt_air_fraction=air_fraction,
                  aligned=bool(air_fraction is None or air_fraction >= 0.5))
    return GroundTruth(masks, spacing, ct.affine, dict(sides), checks)


def _surface(mask):
    return mask & ~ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(3, 1))


def surface_distances(a, b, spacing):
    """Symmetric surface distances (mm) between two non-empty boolean masks."""
    both = a | b
    lo = np.maximum(np.argwhere(both).min(axis=0) - 2, 0)
    hi = np.minimum(np.argwhere(both).max(axis=0) + 3, a.shape)
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    sa, sb = _surface(a[box]), _surface(b[box])
    to_b = ndi.distance_transform_edt(~sb, sampling=spacing)
    to_a = ndi.distance_transform_edt(~sa, sampling=spacing)
    return to_b[sa], to_a[sb]


def compare_masks(pred, gt, spacing, voxel_ml):
    """Overlap, boundary and volume metrics for one patient side."""
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    n_pred, n_gt = int(pred.sum()), int(gt.sum())
    inter = int(np.count_nonzero(pred & gt))
    row = dict(pred_ml=round(n_pred * voxel_ml, 3), gt_ml=round(n_gt * voxel_ml, 3),
               volume_diff_ml=round((n_pred - n_gt) * voxel_ml, 3),
               volume_diff_pct=round(100 * (n_pred - n_gt) / n_gt, 2) if n_gt else None,
               small_gt=bool(n_gt * voxel_ml < SMALL_GT_ML))
    if not n_pred and not n_gt:
        row.update(status='both_empty', dice=None, iou=None, precision=None, recall=None, hd95_mm=None, assd_mm=None)
        return row
    row.update(dice=round(2 * inter / (n_pred + n_gt), 4), iou=round(inter / (n_pred + n_gt - inter), 4),
               precision=round(inter / n_pred, 4) if n_pred else None,
               recall=round(inter / n_gt, 4) if n_gt else None)
    if not n_gt:
        row.update(status='false_positive', hd95_mm=None, assd_mm=None)
    elif not n_pred:
        row.update(status='missed', hd95_mm=None, assd_mm=None)
    else:
        d_ab, d_ba = surface_distances(pred, gt, spacing)
        row.update(status='ok', hd95_mm=round(float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95))), 3),
                   assd_mm=round(float((d_ab.sum() + d_ba.sum()) / (len(d_ab) + len(d_ba))), 3))
    return row


def evaluate_mask(pred, gt):
    """Per side, side-agnostic union, and a laterality-swap diagnostic."""
    pred = np.asarray(pred)
    if pred.shape != gt.masks['left'].shape:
        raise ValueError(f'预测 mask 尺寸 {pred.shape} 与真值 {gt.masks["left"].shape} 不一致。')
    sides = {side: compare_masks(pred == PRED_LABELS[side], gt.masks[side], gt.spacing, gt.voxel_ml)
             for side in SIDES}
    union = compare_masks(pred > 0, gt.masks['left'] | gt.masks['right'], gt.spacing, gt.voxel_ml)
    swapped = [compare_masks(pred == PRED_LABELS[a], gt.masks[b], gt.spacing, gt.voxel_ml)['dice']
               for a, b in (('left', 'right'), ('right', 'left'))]
    swapped = [value for value in swapped if value is not None]
    straight = [row['dice'] for row in sides.values() if row['dice'] is not None]
    return dict(sides=sides, union=union,
                laterality_swapped=bool(swapped and straight and np.mean(swapped) > np.mean(straight) + 0.2),
                gt_label_values=gt.label_values, checks=gt.checks)


def evaluate_mask_file(mask_path, gt):
    image = nib.load(str(mask_path))
    data = np.rint(np.asanyarray(image.dataobj)).astype(np.int16)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    return evaluate_mask(data, gt)


def guess_label_path(ct_path):
    """NasalSeg-style pairing: images/P001_img.nrrd -> labels/P001_seg.nrrd."""
    ct_path = Path(ct_path)
    key = case_key(ct_path.name)
    folder = ct_path.parent
    for candidate_dir in (folder.parent / 'labels', folder.parent / 'labelsTr', folder):
        if not candidate_dir.is_dir():
            continue
        for path in sorted(candidate_dir.iterdir()):
            if path != ct_path and path.is_file() and case_key(path.name) == key and _is_label_name(path.name):
                return path
    return None


_IMAGE_TOKENS = ('_img', '_image', '_ct', '_0000', '-img', '-image')
_LABEL_TOKENS = ('_seg', '_label', '_labels', '_mask', '_gt', '-seg', '-label')


def _strip_ext(name):
    lower = name.lower()
    for ext in ('.nii.gz', '.nii', '.nrrd'):
        if lower.endswith(ext):
            return name[:-len(ext)]
    return Path(name).stem


def _is_label_name(name):
    return _strip_ext(name).lower().endswith(_LABEL_TOKENS)


def case_key(name):
    stem = _strip_ext(name)
    lower = stem.lower()
    for token in _IMAGE_TOKENS + _LABEL_TOKENS:
        if lower.endswith(token):
            return stem[:-len(token)]
    return stem


def find_cases(dataset, *, dedupe=True):
    """Pair images/ and labels/ by case key; optionally skip voxel-identical scans."""
    dataset = Path(dataset)
    image_dir, label_dir = dataset / 'images', dataset / 'labels'
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise ValueError('数据集目录需包含 images/ 和 labels/ 两个子目录。')
    from .ct_io import is_supported
    labels = {case_key(p.name): p for p in label_dir.iterdir() if p.is_file() and is_supported(p)}
    cases, seen = [], {}
    for path in sorted(p for p in image_dir.iterdir() if p.is_file() and is_supported(p)):
        key = case_key(path.name)
        if key not in labels:
            continue
        row = dict(case=key, image=path, label=labels[key], duplicate_of=None)
        if dedupe:
            image = load_image(path)
            digest = hashlib.sha256(np.ascontiguousarray(np.asanyarray(image.dataobj)).tobytes()
                                    + np.round(image.affine, 4).tobytes()).hexdigest()
            if digest in seen:
                row['duplicate_of'] = seen[digest]
            else:
                seen[digest] = key
        cases.append(row)
    if not cases:
        raise ValueError('没有找到成对的图像和标签文件。')
    return cases


def summarize(rows, *, key='dice'):
    """Mean/SD/median/IQR over rows that have a value for ``key``."""
    values = np.array([row[key] for row in rows if row.get(key) is not None], dtype=float)
    if not len(values):
        return dict(n=0)
    q1, median, q3 = np.percentile(values, (25, 50, 75))
    return dict(n=int(len(values)), mean=round(float(values.mean()), 4), sd=round(float(values.std(ddof=1)) if len(values) > 1 else 0.0, 4),
                median=round(float(median), 4), q1=round(float(q1), 4), q3=round(float(q3), 4),
                min=round(float(values.min()), 4), max=round(float(values.max()), 4))
