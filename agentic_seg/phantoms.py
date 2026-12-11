"""Synthetic scans with known labels, for tests and for ``python -m agentic_seg demo``.

They check that the machinery works for other windows, scales and target layouts.
They are geometry, not anatomy: a phantom result says nothing about accuracy on
patients.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


def _grid(shape, spacing):
    """World coordinates (mm) centred on the volume; RAS: +x right, +y anterior, +z superior."""
    axes = [(np.arange(n) - (n - 1) / 2) * s for n, s in zip(shape, spacing)]
    return np.meshgrid(*axes, indexing='ij')


def _ellipsoid(X, Y, Z, centre, radii):
    return ((X - centre[0]) / radii[0]) ** 2 + ((Y - centre[1]) / radii[1]) ** 2 + ((Z - centre[2]) / radii[2]) ** 2 <= 1


def _tube(X, Y, Z, a, b, radius):
    """Points within ``radius`` of the segment a-b."""
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a
    t = ((X - a[0]) * d[0] + (Y - a[1]) * d[1] + (Z - a[2]) * d[2]) / float(d @ d)
    t = np.clip(t, 0, 1)
    return (X - a[0] - t * d[0]) ** 2 + (Y - a[1] - t * d[1]) ** 2 + (Z - a[2] - t * d[2]) ** 2 <= radius ** 2


def _finish(data, shape, spacing, seed, noise=12.0):
    rng = np.random.default_rng(seed)
    data = data + rng.normal(0, noise, shape).astype(np.float32)
    affine = np.diag([*spacing, 1.0]).astype(float)
    affine[:3, 3] = [-(n - 1) / 2 * s for n, s in zip(shape, spacing)]
    return data.astype(np.float32), affine


def head_phantom(seed=0, scale=(1.0, 0.0), pharynx_label=5, cells=False):
    """Head with two maxillary sinuses, thin nasal passages, nostrils and a pharynx.

    Labels (the NasalSeg convention): 1 = patient right sinus, 2 = left sinus, 3 = right
    nasal passage, 4 = left nasal passage, ``pharynx_label`` = pharynx. The passages join
    the pharynx without a wall and reach the sinuses through narrow ostia; the nostrils
    leave through the bottom of the scan. ``cells=True`` adds two unlabelled air cells
    above the sinus roofs, each hanging on a passage through a narrow opening.
    ``scale=(gain, offset)`` stores intensity as gain * HU + offset (a scanner without HU).
    """
    shape, spacing = (150, 180, 96), (1.0, 1.0, 1.0)
    X, Y, Z = _grid(shape, spacing)
    data = np.full(shape, -1000.0, dtype=np.float32)
    head = _ellipsoid(X, Y, Z, (0, 0, 0), (62, 78, 200)) & (np.abs(Z) < 60)
    data[head] = 40.0
    truth = np.zeros(shape, dtype=np.uint8)
    right = _ellipsoid(X, Y, Z, (27, 18, 0), (13, 16, 17))
    left = _ellipsoid(X, Y, Z, (-27, 18, 0), (13, 16, 17))
    pharynx = _tube(X, Y, Z, (0, -42, -60), (0, -42, 22), 9.0)
    passages = np.zeros(shape, dtype=bool)
    for side in (-1, 1):                               # thin, wall-less passages from pharynx to nostril
        passages |= (np.abs(X - side * 4.0) <= 1.2) & (Y > -42) & (Y < 58) & (np.abs(Z - 4) <= 14) & head
        passages |= _tube(X, Y, Z, (side * 4.0, 55, -8), (side * 4.0, 55, -60), 2.0)     # nostril
        passages |= _tube(X, Y, Z, (side * 5, 2, 12), (side * 15, 12, 10), 1.6)          # ostium
    passages |= _tube(X, Y, Z, (0, -42, 14), (-4, -30, 8), 5.0) | _tube(X, Y, Z, (0, -42, 14), (4, -30, 8), 5.0)
    extra = np.zeros(shape, dtype=bool)
    if cells:
        for side in (-1, 1):
            extra |= _ellipsoid(X, Y, Z, (side * 14, 20, 30), (6, 6, 6)) | \
                _tube(X, Y, Z, (side * 14, 20, 30), (side * 5, 20, 14), 1.3)
    nasal = passages & head & ~pharynx & (Y > -33)
    for mask, value in ((nasal & (X > 0), 3), (nasal & (X < 0), 4), (right, 1), (left, 2),
                        (pharynx & head, pharynx_label)):
        truth[mask] = value
    data[(right | left | pharynx | passages | extra) & head] = -1000.0
    bone = head & ~_ellipsoid(X, Y, Z, (0, 0, 0), (58, 74, 200)) & (data > 0)
    data[bone] = 900.0
    data = data * scale[0] + scale[1]
    data, affine = _finish(data, shape, spacing, seed)
    return data, truth, affine


def chest_phantom(seed=0):
    """Chest with two lungs crossed by vessels, a trachea with two main bronchi, spine and table.

    Labels: 1 = patient left lung, 2 = patient right lung, 3 = trachea and main bronchi.
    """
    shape, spacing = (170, 124, 130), (2.0, 2.0, 2.0)
    X, Y, Z = _grid(shape, spacing)
    rng = np.random.default_rng(seed)
    data = np.full(shape, -1000.0, dtype=np.float32)
    body = ((X / 150) ** 2 + (Y / 100) ** 2 <= 1) & (np.abs(Z) < 400)
    data[body] = 40.0
    lungs = {1: _ellipsoid(X, Y, Z, (-72, 5, -10), (52, 70, 100)), 2: _ellipsoid(X, Y, Z, (72, 5, -10), (52, 70, 100))}
    airway = _tube(X, Y, Z, (0, 5, 130), (0, 5, 30), 9.0)
    for side in (-1, 1):
        airway |= _tube(X, Y, Z, (0, 5, 30), (side * 40, 5, 0), 6.0)
    truth = np.zeros(shape, dtype=np.uint8)
    for label, mask in lungs.items():
        data[mask] = -860.0
        truth[mask] = label
        hilum = np.array([np.sign(-1 if label == 1 else 1) * 40.0, 5.0, 0.0])
        for _ in range(7):                             # vessels: soft-tissue tubes from the hilum
            end = hilum + rng.normal(0, 1, 3) * (30, 45, 70) + (np.sign(hilum[0]) * 30, 0, 0)
            vessel = _tube(X, Y, Z, hilum, end, rng.uniform(2.5, 4.0)) & mask
            data[vessel] = 40.0; truth[vessel] = 0
    data[airway & body] = -1000.0
    truth[airway & body] = 3
    data[_tube(X, Y, Z, (0, -70, -130), (0, -70, 130), 18.0)] = 600.0           # spine
    data[(np.abs(Y + 116) <= 4) & (np.abs(X) < 160)] = 100.0                  # table, not part of the body
    data, affine = _finish(data, shape, spacing, seed)
    return data, truth, affine


def abdomen_phantom(seed=0):
    """Abdomen with a spine and five small dense bodies.

    Labels: 1 = stone in the patient's left kidney, 2 = two stones on the right (kidney, ureter).
    Unlabelled distractors: a vascular calcification next to the spine, a pelvic phlebolith.
    """
    shape, spacing = (200, 140, 120), (1.5, 1.5, 1.5)
    X, Y, Z = _grid(shape, spacing)
    data = np.full(shape, -1000.0, dtype=np.float32)
    data[(X / 140) ** 2 + (Y / 95) ** 2 <= 1] = 40.0
    data[_tube(X, Y, Z, (0, -60, -200), (0, -60, 200), 20.0)] = 700.0           # spine: one large dense body
    truth = np.zeros(shape, dtype=np.uint8)
    for label, centre, radii in ((1, (-60, -30, 10), (4.5, 3.5, 3.5)), (2, (58, -28, 0), (3.5, 3.5, 3.0)),
                                 (2, (64, -34, -30), (3.0, 3.0, 3.0))):
        stone = _ellipsoid(X, Y, Z, centre, radii)
        data[stone] = 900.0; truth[stone] = label
    data[_ellipsoid(X, Y, Z, (9, -32, 0), (3.0, 3.0, 3.0))] = 700.0             # aortic calcification
    data[_ellipsoid(X, Y, Z, (40, -20, -78), (3.0, 3.0, 3.0))] = 800.0          # pelvic phlebolith
    data, affine = _finish(data, shape, spacing, seed)
    return data, truth, affine


PHANTOMS = {
    'chest_lungs_trachea': ('chest', chest_phantom, {}),
    'urinary_stones': ('abdomen', abdomen_phantom, {}),
    'maxillary_sinus_generic': ('head', head_phantom, {}),
    'nasopharynx': ('head', head_phantom, {}),
    'nasal_airway': ('head_cells', head_phantom, dict(cells=True)),
    'pharyngeal_airway_cbct': ('head_unscaled', head_phantom, dict(scale=(1.2, 1400.0), pharynx_label=7)),
}


def save_phantom(directory, name, data, truth, affine):
    """Write ``images/<name>.nii.gz`` and ``labels/<name>.nii.gz`` (millimetre units set)."""
    directory = Path(directory)
    paths = []
    for folder, array, dtype in (('images', data, np.float32), ('labels', truth, np.uint8)):
        (directory / folder).mkdir(parents=True, exist_ok=True)
        image = nib.Nifti1Image(np.asarray(array, dtype=dtype), affine)
        image.header.set_xyzt_units('mm')
        path = directory / folder / f'{name}.nii.gz'
        nib.save(image, str(path)); paths.append(path)
    return tuple(paths)
