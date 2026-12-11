"""Rule-based landmarks that turn 'where does it end' into a short list of plane options.

A landmark is a default, not a decision: the planes offered around it go to the same
decision step as every other option set.
"""
from __future__ import annotations

import numpy as np


def partition_height(region, mid_index, spacing, half_width_mm=15.0, gap_mm=5.0, rows=None):
    """Height (mm) of a midline partition in every coronal slice of a region.

    In one left-right row, a partition voxel is a non-region voxel that has region on
    both sides within ``half_width_mm`` of the midline. A row counts when such a voxel
    lies within ``gap_mm`` of the midline (so a deviated partition is still found); the
    result is the number of counted rows times the slice thickness, per coronal index.
    ``rows`` restricts the inferior-superior range (a slice).
    """
    w = max(1, int(round(half_width_mm / spacing[0]))); g = max(1, int(round(gap_mm / spacing[0])))
    lo, hi = max(0, mid_index - w), min(region.shape[0], mid_index + w)
    band = region[lo:hi, :, rows if rows is not None else slice(None)]
    from_left = np.maximum.accumulate(band, axis=0)
    from_right = np.maximum.accumulate(band[::-1], axis=0)[::-1]
    partition = ~band & from_left & from_right
    centre = mid_index - lo
    near = partition[max(0, centre - g):centre + g + 1].any(axis=0)       # (coronal index, row)
    return near.sum(axis=1) * float(spacing[2])


def run_end(profile, start, step, threshold, patience=4):
    """Walk from ``start`` in direction ``step``; last index where profile >= threshold
    before it stays below for ``patience`` consecutive indices. None when never reached."""
    index, last, missed = int(start), None, 0
    while 0 <= index < len(profile):
        if profile[index] >= threshold:
            last, missed = index, 0
        else:
            missed += 1
            if last is not None and missed >= patience:
                break
        index += step
    return last


def plane_options(index, offsets_mm, spacing_mm, size):
    """Slice indices of the planes at ``index`` + each offset, clipped to the volume."""
    return [int(np.clip(round(index + offset / spacing_mm), 0, size - 1)) for offset in offsets_mm]
