"""Agreement with a reference label file, per target (same metric code as the sinus evaluation)."""
from __future__ import annotations

import nibabel as nib
import numpy as np


def dice(a, b):
    total = int(a.sum()) + int(b.sum())
    return 2.0 * int(np.count_nonzero(a & b)) / total if total else None


def score(labelmap, reference, spec, scan, window=None):
    """Per-target overlap and surface metrics.

    ``reference_in_window`` is the fraction of the reference that lies inside the task's
    intensity window: a reference that also covers mucosa or bone cannot be matched by
    a mask that is made of the window material only.
    """
    from sinus_vlm.evaluation import compare_masks
    rows = {}
    for target in spec.targets:
        if target.name not in reference:
            continue
        truth = reference[target.name]
        row = compare_masks(labelmap == target.label, truth, scan.spacing, scan.voxel_ml)
        if window is not None and truth.any():
            row['reference_in_window'] = round(float(window.mask(scan.data[truth]).mean()), 3)
        rows[target.name] = row
    return rows
