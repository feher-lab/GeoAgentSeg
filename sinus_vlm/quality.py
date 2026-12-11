"""Deterministic input/export quality nodes; no model calls or accuracy claims."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import nibabel as nib
import numpy as np


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inspect_input(case):
    volume = case.volume
    step = max(1, int(volume.data.size // 1_000_000))
    sample = volume.data.ravel(order='K')[::step]
    normalized = volume.canonical.affine[:3, :3] / volume.spacing
    return dict(node='input_quality', input_path=str(case.options.ct.resolve()),
        input_sha256=sha256_file(case.options.ct), native_shape=list(volume.original.shape),
        canonical_shape=list(volume.data.shape), spacing_mm=volume.spacing.tolist(),
        native_affine=volume.original.affine.tolist(), canonical_affine=volume.canonical.affine.tolist(),
        canonical_axis_aligned=bool(np.allclose(normalized, np.eye(3), atol=.02)),
        intensity_offset=case.options.intensity_offset,
        sampled_working_intensity=dict(sample_stride=step, sample_count=len(sample),
            percentiles=dict(zip(('p0','p1','p50','p99','p100'),
                [float(x) for x in np.percentile(sample, (0,1,50,99,100))]))),
        intensity_calibration='Offset is explicit; HU calibration is not inferred from image appearance.',
        checks=dict(finite=bool(np.isfinite(sample).all()),
            spacing_positive=bool(np.all(volume.spacing > 0)), units_mm=volume.original.header.get_xyzt_units()[0]=='mm'))


def inspect_export(case, mask, meshes):
    path = case.options.output / 'maxillary_mask.nii.gz'
    image = nib.load(str(path))
    canonical = nib.as_closest_canonical(image)
    checks = dict(shape=image.shape == case.volume.original.shape,
        affine=bool(np.allclose(image.affine, case.volume.original.affine, rtol=0, atol=1e-5)),
        units_mm=image.header.get_xyzt_units()[0]=='mm', uint8=image.get_data_dtype()==np.dtype('uint8'),
        canonical_shape=canonical.shape==mask.shape,
        canonical_affine=bool(np.allclose(canonical.affine, case.volume.canonical.affine, rtol=0, atol=1e-5)),
        labels=bool(np.isin(np.asanyarray(image.dataobj),(0,1,2)).all()),
        exact_voxel_roundtrip=bool(np.array_equal(np.asanyarray(canonical.dataobj), mask)))
    if not all(checks.values()):
        raise ValueError('Exported mask failed independent spatial/label validation.')
    return dict(node='export_quality', checks=checks, passed=True, meshes=meshes,
                limitation='Software geometry validation does not measure anatomical accuracy.')


def runtime_info():
    versions = {}
    for package in ('numpy','scipy','nibabel','scikit-image','Pillow','trimesh','streamlit'):
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = None
    source=Path(__file__).resolve().parent
    return dict(python=platform.python_version(), platform=platform.platform(), packages=versions,
        working_directory=str(Path.cwd()),
        source_sha256={path.relative_to(source).as_posix():sha256_file(path) for path in sorted(source.rglob('*.py'))})


def write_artifact_manifest(output, status):
    """Call after the final journal event so logged-file hashes remain stable."""
    root = Path(output)
    entries = []
    for path in sorted(root.rglob('*')):
        if path.is_file() and path != root/'artifacts.json' and not path.name.endswith('.tmp'):
            entries.append(dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size,
                                sha256=sha256_file(path)))
    manifest = dict(version=1, status=status, file_count=len(entries), files=entries,
                    excludes=['artifacts.json (this file)'])
    (root/'artifacts.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest
