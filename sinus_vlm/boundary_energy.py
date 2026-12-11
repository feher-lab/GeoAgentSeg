"""Deterministic anisotropic binary boundary energy; no learned local model.

Red/black coordinate descent optimizes a contrast-sensitive 6-neighbour Potts
energy inside a fixed editable shell. The caller independently validates the
result. This is a local optimum, not a graph-cut/global-optimum implementation.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np


@dataclass(frozen=True)
class EnergyParameters:
    intensity_center: float = -500.0
    intensity_scale: float = 150.0
    contrast_hu: float = 150.0
    anchor_weight: float = 0.9
    pairwise_weight: float = 0.35
    max_sweeps: int = 8


def _edges(data, spacing, contrast):
    edges = []
    for axis in range(3):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        difference = (data[hi] - data[lo]) / contrast
        weights = (float(np.min(spacing)) / spacing[axis]) * np.exp(-0.5 * difference ** 2)
        edges.append((lo, hi, weights.astype(np.float32)))
    return edges


def _energy(binary, unary, edges, pairwise):
    value = float(np.sum(unary[binary], dtype=np.float64))
    return value + pairwise * sum(float(np.sum(w * (binary[lo] != binary[hi]), dtype=np.float64))
                                  for lo, hi, w in edges)


def energy_value(data, spacing, original, binary, *, style_bias=0.0, parameters=None):
    """Evaluate the same objective after range selection or independent gates."""
    p = parameters or EnergyParameters()
    values = np.asarray(data, dtype=np.float32)
    unary = np.clip((values - p.intensity_center) / p.intensity_scale, -8, 8)
    unary = unary + p.anchor_weight * (1 - 2 * original.astype(np.float32)) - style_bias
    return _energy(binary, unary, _edges(values, np.asarray(spacing), p.contrast_hu), p.pairwise_weight)


def optimize_boundary(data, spacing, original, current, editable, *, budget,
                      style_bias=0.0, parameters=None):
    """Return binary proposal, per-voxel gains and JSON diagnostics.

    Budget counts XOR against *original*, including previous-stage changes.
    Ties retain the current value. All arrays are copied or treated read-only.
    Personal style is a bounded soft unary bias, never an editable-region change.
    """
    p = parameters or EnergyParameters()
    values = np.asarray(data, dtype=np.float32)
    spacing = np.asarray(spacing, dtype=float)
    if (values.ndim != 3 or spacing.shape != (3,) or not np.isfinite(spacing).all()
            or np.any(spacing <= 0) or not np.isfinite(values).all()):
        raise ValueError('Boundary energy requires finite 3D intensities and positive spacing.')
    for a in (original, current, editable):
        if not isinstance(a, np.ndarray) or a.shape != values.shape or a.dtype != bool:
            raise ValueError('Boundary energy requires aligned boolean regions.')
    if type(budget) is not int or budget < np.count_nonzero(original != current):
        raise ValueError('Current mask already exceeds the fixed-anchor budget.')
    if not isinstance(style_bias, (int, float)) or not math.isfinite(style_bias) or abs(style_bias) > .25:
        raise ValueError('Personal boundary bias must be finite and within [-0.25, 0.25].')
    numeric = (p.intensity_center, p.intensity_scale, p.contrast_hu, p.anchor_weight, p.pairwise_weight)
    if (not all(math.isfinite(v) for v in numeric) or p.intensity_scale <= 0 or p.contrast_hu <= 0
            or p.anchor_weight < 0 or p.pairwise_weight < 0
            or type(p.max_sweeps) is not int or not 1 <= p.max_sweeps <= 32):
        raise ValueError('Invalid boundary energy parameters.')
    unary = np.clip((values - p.intensity_center) / p.intensity_scale, -8, 8)
    unary = unary + p.anchor_weight * (1 - 2 * original.astype(np.float32)) - style_bias
    edges = _edges(values, spacing, p.contrast_hu)
    result = current.copy()
    parity = np.zeros(values.shape, dtype=np.uint8)
    for axis, size in enumerate(values.shape):
        shape = [1, 1, 1]; shape[axis] = size
        parity ^= (np.arange(size, dtype=np.uint8) % 2).reshape(shape)
    before = _energy(result, unary, edges, p.pairwise_weight)
    history = [before]
    gains = np.zeros(values.shape, dtype=np.float32)
    for _ in range(p.max_sweeps):
        changed = 0
        for color in (0, 1):
            delta = unary.copy()  # E(label=1) - E(label=0), with neighbours fixed.
            for lo, hi, weights in edges:
                delta[lo] += p.pairwise_weight * weights * (1 - 2 * result[hi].astype(np.float32))
                delta[hi] += p.pairwise_weight * weights * (1 - 2 * result[lo].astype(np.float32))
            wanted = np.where(delta < -1e-6, True, np.where(delta > 1e-6, False, result))
            flip = editable & (parity == color) & (wanted != result)
            undo = flip & (wanted == original)
            changed += int(undo.sum())
            result[undo] = wanted[undo]
            remaining = budget - int(np.count_nonzero(result != original))
            new = np.flatnonzero(flip & ~undo)
            if remaining > 0 and new.size:
                order = np.argsort(-np.abs(delta).ravel()[new], kind='stable')
                selected = new[order[:remaining]]
                result.ravel()[selected] = wanted.ravel()[selected]
                changed += int(selected.size)
            gains = np.abs(delta)
        history.append(_energy(result, unary, edges, p.pairwise_weight))
        if not changed:
            break
    if history[-1] > before + max(1e-5, abs(before) * 1e-7):
        raise ValueError('Boundary optimization increased its declared energy.')
    return result, gains, dict(algorithm='anisotropic_potts_red_black_icm_v1',
        parameters=asdict(p), style_bias=float(style_bias), initial_energy=before,
        final_energy=history[-1], energy_trace=history, sweeps=len(history)-1,
        changed_voxels=int(np.count_nonzero(result != current)),
        fixed_anchor_changed_voxels=int(np.count_nonzero(result != original)),
        global_optimum_claimed=False, accuracy_improvement_claimed=False)
