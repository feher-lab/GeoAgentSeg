"""One loaded image in canonical RAS orientation, with optional intensity calibration.

CT and CBCT files (NIfTI / NRRD) go through ``sinus_vlm.core.load_volume`` exactly as
before, so existing CT results are voxel-identical. Every other source (MRI, ultrasound,
radiographs, DICOM folders, MetaImage, pictures) is read by :mod:`agentic_seg.imaging`.

Intensity scales (``Window.calibrate``):

``none``        values as stored (CT: Hounsfield units, with the loader's +-1000 repair)
``air_tissue``  two-point rescale: measured air peak -> -1000, soft-tissue peak -> 0 (CBCT)
``percentile``  for images without a physical scale (MRI, ultrasound, radiographs): the
                1st / 99th percentile of the non-background values -> 0 / 1000, so a
                task's window is written in "normalised units" that mean the same thing
                in every image of a dataset
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .imaging import as_source, is_legacy_ct, read_image, robust_scale, to_volume


@dataclass
class Scan:
    volume: object = field(repr=False)      # sinus_vlm.core.Volume: file geometry, used to save masks
    data: np.ndarray = field(repr=False)    # canonical RAS intensities after calibration
    calibration: dict = field(default_factory=dict)
    modality: str = 'CT'
    source: str = ''

    @property
    def spacing(self):
        return self.volume.spacing

    @property
    def affine(self):
        return self.volume.canonical.affine

    @property
    def shape(self):
        return self.data.shape

    @property
    def voxel_ml(self):
        return float(np.prod(self.spacing) / 1000)

    @property
    def is_2d(self):
        """A picture (radiograph, ultrasound frame): one voxel thick along some axis."""
        return min(self.data.shape) == 1

    @property
    def flat_axis(self):
        return int(np.argmin(self.data.shape)) if self.is_2d else None


def load_scan(path, window=None, intensity_offset=0.0, modality=None) -> Scan:
    """Load any supported image (see :mod:`agentic_seg.imaging`) in mm units, RAS orientation."""
    source = as_source(path, modality or 'CT')
    if modality and source.modality != modality:
        from dataclasses import replace
        source = replace(source, modality=modality)
    volume = None
    if is_legacy_ct(source):
        from sinus_vlm.core import load_volume
        try:
            volume = load_volume(source.path, intensity_offset)
            calibration = dict(method='none', loader_auto_offset=float(volume.auto_offset))
        except ValueError as problem:
            # TotalSegmentator and COVID-19 CT leave the spatial unit unset: read below as mm
            if 'Spatial units' not in str(problem):
                raise
    if volume is None:
        volume = to_volume(read_image(source))
        auto = 0.0
        if source.value_window is not None:
            low, high = (float(v) for v in source.value_window)
            volume.data = (volume.data.astype(np.float32) * ((high - low) / 255.0) + low).astype(np.float32)
        if intensity_offset:
            volume.data += float(intensity_offset)
        elif source.value_window is not None:
            pass
        elif source.modality in ('CT', 'CBCT'):
            from sinus_vlm.core import detect_shifted_intensity
            auto = float(detect_shifted_intensity(volume.data))     # the same narrow +1000 repair as for CT files
            volume.data += auto
        calibration = dict(method='none', loader_auto_offset=auto)
        if source.value_window is not None:
            calibration['value_window'] = list(source.value_window)
    data = volume.data
    if window is not None and window.calibrate == 'air_tissue':
        from sinus_vlm.calibration import measure
        stats = measure(data)
        air, tissue = stats.get('air_peak'), stats.get('tissue_peak')
        calibration.update(method='air_tissue', air_peak=air, tissue_peak=tissue, applied=False)
        if air is not None and tissue is not None and tissue - air >= 300 \
                and (abs(air + 1000) > 80 or abs(tissue) > 150):
            data = (data - air) * (1000.0 / (tissue - air)) - 1000.0
            calibration['applied'] = True
    elif window is not None and window.calibrate == 'percentile':
        low, high, background = robust_scale(data)
        calibration.update(method='percentile', p1=low, p99=high, background_fraction=round(background, 4),
                           applied=high > low)
        if high > low:
            data = (data - low) * (1000.0 / (high - low))
    return Scan(volume, np.asarray(data, dtype=np.float32), calibration, source.modality, str(source.path))
