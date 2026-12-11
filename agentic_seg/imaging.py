"""Reading any supported medical image into one geometry: a 3D NIfTI image in millimetres.

Everything downstream (operators, priors, rendering, scoring) works on a 3D array in
canonical RAS orientation. This module brings every source to that form:

========================  ===============================================================
NIfTI ``.nii`` ``.nii.gz``  as stored; 2D files get a third axis of length 1; 4D files keep
                          one channel (``channel``); a header whose affine contradicts its
                          own voxel sizes (ACDC) is rebuilt from the voxel sizes
NRRD ``.nrrd``            through the sinus_vlm reader (also Slicer ``.seg.nrrd`` masks)
MetaImage ``.mha`` ``.mhd`` own reader (zlib or raw); ITK's LPS world converted to RAS
DICOM series (a folder)   pydicom, sorted along the slice normal; rescale slope/intercept
PNG / TIFF / JPEG / BMP   2D raster; pixel size from ``spacing_mm`` (else 1 = pixel units)
========================  ===============================================================

A 2D image becomes a volume of shape (columns, rows, 1): image right = +x, image top = +y,
so the rendered plane looks like the original picture. Its slice thickness is 1 mm, which
only enters volumes (reported in ml = mm^3 / 1000 for a 1 mm slab, i.e. cm^2 / 10).

CT keeps going through ``sinus_vlm.core.load_volume`` unchanged (see ``scan.load_scan``),
so every existing CT result stays voxel-identical.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import zlib

import nibabel as nib
import numpy as np

MODALITIES = ('CT', 'CBCT', 'MR', 'US', 'XR')
RASTER = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
META = ('.mha', '.mhd')


@dataclass(frozen=True)
class ImageSource:
    """Where an image is and how to read it. A plain path is the same as ImageSource(path)."""

    path: object
    modality: str = 'CT'
    channel: int | None = None          # 4D / multi-channel file: the channel to keep
    spacing_mm: object = None           # pixel size of a raster (float or (row, col)); overrides headers
    colour_planes: bool = False         # a 3D file whose last axis holds colour planes (PSFHS): average them
    # 8-bit images that store a display window: (low, high) = the HU that 0 and 255 stand for
    value_window: tuple | None = None
    note: str = ''

    def __post_init__(self):
        if self.modality not in MODALITIES:
            raise ValueError(f'modality must be one of {MODALITIES}.')

    @property
    def name(self):
        return Path(self.path).name


def as_source(item, modality='CT'):
    return item if isinstance(item, ImageSource) else ImageSource(Path(item), modality)


def _suffix(path):
    name = Path(path).name.lower()
    for ext in ('.nii.gz', '.seg.nrrd', '.nrrd', '.nii') + META + RASTER:
        if name.endswith(ext):
            return ext
    return Path(path).suffix.lower()


def is_legacy_ct(source):
    """True when the CT path of sinus_vlm reads this source exactly as before."""
    source = as_source(source)
    return (source.modality in ('CT', 'CBCT') and source.channel is None and source.spacing_mm is None
            and not source.colour_planes and source.value_window is None and Path(source.path).is_file()
            and _suffix(source.path) in ('.nii', '.nii.gz', '.nrrd', '.seg.nrrd'))


# -------------------------------------------------------------------------------- readers

def _nifti(array, affine):
    image = nib.Nifti1Image(np.asarray(array), affine)
    image.header.set_xyzt_units('mm')
    image.set_qform(affine, 1)
    image.set_sform(affine, 1)
    return image


def _raster_affine(spacing_mm):
    """Affine of a (columns, rows, 1) array: column -> +x, row -> -y (image top is +y)."""
    if spacing_mm is None:
        row = col = 1.0
    elif np.ndim(spacing_mm) == 0:
        row = col = float(spacing_mm)
    else:
        row, col = (float(v) for v in spacing_mm)
    return np.diag([col, -row, 1.0, 1.0])


def _plane_to_volume(plane):
    """(rows, cols) picture -> (cols, rows, 1) array."""
    return np.ascontiguousarray(np.asarray(plane).T[:, :, None])


def read_raster(path, spacing_mm=None, grey=True):
    from PIL import Image
    with Image.open(path) as picture:
        if picture.mode in ('1', 'L', 'I', 'I;16', 'I;16B', 'I;16L', 'F'):
            plane = np.asarray(picture)
        else:
            plane = np.asarray(picture.convert('RGB'))
    if plane.ndim == 3:
        plane = plane.mean(axis=2) if grey else plane[..., 0]
    if plane.dtype == bool:
        plane = plane.astype(np.uint8)
    return _nifti(_plane_to_volume(plane), _raster_affine(spacing_mm))


_MET_TYPES = {'MET_UCHAR': np.uint8, 'MET_CHAR': np.int8, 'MET_USHORT': np.uint16, 'MET_SHORT': np.int16,
              'MET_UINT': np.uint32, 'MET_INT': np.int32, 'MET_FLOAT': np.float32, 'MET_DOUBLE': np.float64,
              'MET_ULONG_LONG': np.uint64, 'MET_LONG_LONG': np.int64}


def read_metaimage_array(path):
    """(array in ITK index order x, y, z, header dict) of an .mha / .mhd file."""
    path = Path(path)
    raw = path.read_bytes()
    header, offset = {}, 0
    while True:
        end = raw.index(b'\n', offset)
        line = raw[offset:end].decode('latin-1').strip()
        offset = end + 1
        if '=' not in line:
            continue
        key, _, value = line.partition('=')
        header[key.strip()] = value.strip()
        if key.strip() == 'ElementDataFile':
            break
    dims = [int(v) for v in header['DimSize'].split()]
    channels = int(header.get('ElementNumberOfChannels', 1))
    dtype = np.dtype(_MET_TYPES[header['ElementType']])
    dtype = dtype.newbyteorder('>' if header.get('BinaryDataByteOrderMSB', header.get('ElementByteOrderMSB', 'False'))
                               .lower() == 'true' else '<')
    data_file = header['ElementDataFile']
    payload = raw[offset:] if data_file == 'LOCAL' else (path.parent / data_file).read_bytes()
    if header.get('CompressedData', 'False').lower() == 'true':
        payload = zlib.decompress(payload)
    count = int(np.prod(dims)) * channels
    array = np.frombuffer(payload, dtype=dtype, count=count)
    shape = tuple(reversed(dims)) + ((channels,) if channels > 1 else ())
    array = array.reshape(shape)                         # file order: x fastest -> (z, y, x[, c])
    axes = tuple(reversed(range(len(dims)))) + ((len(dims),) if channels > 1 else ())
    return np.ascontiguousarray(np.transpose(array, axes)), header


def read_metaimage(path, colour_planes=False, channel=None):
    array, header = read_metaimage_array(path)
    n = int(header['NDims'])
    spacing = [float(v) for v in header.get('ElementSpacing', ' '.join(['1'] * n)).split()]
    origin = [float(v) for v in header.get('Offset', header.get('Origin', ' '.join(['0'] * n))).split()]
    matrix = header.get('TransformMatrix', header.get('Rotation', header.get('Orientation')))
    direction = (np.array([float(v) for v in matrix.split()]).reshape(n, n).T if matrix else np.eye(n))
    if array.ndim > n:                                   # vector pixels
        array = array.mean(axis=-1) if channel is None else array[..., int(channel)]
    if colour_planes and n == 3:
        array, n = array.mean(axis=2), 2
        spacing, origin, direction = spacing[:2], origin[:2], direction[:2, :2]
    if n == 2:
        # a 2D MetaImage carries no anatomical frame: show it as the picture is stored
        # (x = column to the right, y = row downwards on screen)
        return _nifti(array[:, :, None], _raster_affine((spacing[1], spacing[0])))
    lps = np.eye(4)
    lps[:3, :3] = direction * np.asarray(spacing)[None, :]
    lps[:3, 3] = origin
    ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps          # ITK world is LPS
    return _nifti(array, ras)


def read_dicom_series(folder, files=None):
    """A folder (or list) of single-frame DICOM slices -> NIfTI. Needs pydicom."""
    try:
        import pydicom
    except ImportError:                                  # pragma: no cover - depends on the install
        raise ImportError('Reading DICOM needs pydicom: run  .venv\\Scripts\\pip install pydicom') from None
    paths = sorted(files) if files else sorted(p for p in Path(folder).iterdir() if p.is_file() and not p.name.startswith('.'))
    slices = [pydicom.dcmread(str(p)) for p in paths]
    if not slices:
        raise ValueError(f'{folder}: no DICOM file.')
    iop = np.array([float(v) for v in slices[0].ImageOrientationPatient])
    row_dir, col_dir = iop[:3], iop[3:]                  # direction of increasing column / row index
    normal = np.cross(row_dir, col_dir)
    positions = np.array([[float(v) for v in s.ImagePositionPatient] for s in slices])
    order = np.argsort(positions @ normal)
    slices, positions = [slices[i] for i in order], positions[order]
    planes = []
    for s in slices:
        plane = s.pixel_array.astype(np.float32)
        plane = plane * float(getattr(s, 'RescaleSlope', 1) or 1) + float(getattr(s, 'RescaleIntercept', 0) or 0)
        planes.append(plane.T)                           # (rows, cols) -> (cols, rows)
    volume = np.stack(planes, axis=2)
    dr, dc = (float(v) for v in slices[0].PixelSpacing)  # row spacing, column spacing
    step = (positions[-1] - positions[0]) / (len(slices) - 1) if len(slices) > 1 else \
        normal * float(getattr(slices[0], 'SliceThickness', 1) or 1)
    lps = np.eye(4)
    lps[:3, 0], lps[:3, 1], lps[:3, 2], lps[:3, 3] = row_dir * dc, col_dir * dr, step, positions[0]
    image = _nifti(volume, np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps)
    image.dicom_order = [paths[i] for i in order]        # which file became which slice
    return image


def read_png_stack(files, like, dicom_order=None, transform=None):
    """Per-slice label pictures stacked on the geometry of the image ``like``.

    ``dicom_order`` (from :func:`read_dicom_series`) maps slice positions back to the file
    order the pictures follow, so picture k belongs to DICOM file k.
    """
    from PIL import Image
    files = sorted(files)
    planes = [np.asarray(Image.open(f).convert('L')) for f in files]
    if transform is not None:
        planes = [transform(p) for p in planes]
    if dicom_order is not None:
        names = sorted(dicom_order)
        if len(names) != len(planes):
            raise ValueError(f'{len(planes)} label pictures for {len(names)} DICOM slices.')
        rank = {path: k for k, path in enumerate(names)}
        planes = [planes[rank[path]] for path in dicom_order]
    volume = np.stack([p.T for p in planes], axis=2)
    if volume.shape != like.shape[:3]:
        raise ValueError(f'Label pictures give {volume.shape}, the image is {like.shape[:3]}.')
    return _nifti(volume, like.affine)


def _fix_nifti(image, channel=None):
    data_shape = image.shape
    if len(data_shape) == 2:
        data = np.asanyarray(image.dataobj)[:, :, None]
        affine = image.affine.copy()
        image = _nifti(data, affine)
    elif len(data_shape) == 4:
        if data_shape[3] == 1:
            image = _nifti(np.asanyarray(image.dataobj)[..., 0], image.affine)
        elif channel is None:
            raise ValueError(f'{data_shape[3]} channels in a 4D image: say which one (ImageSource.channel).')
        else:
            image = _nifti(np.asanyarray(image.dataobj)[..., int(channel)], image.affine)
    elif len(data_shape) != 3:
        raise ValueError(f'Unsupported image shape {data_shape}.')
    zooms = np.asarray(image.header.get_zooms()[:3], dtype=float)
    sizes = nib.affines.voxel_sizes(image.affine)
    if np.all(zooms > 0) and np.any(np.abs(sizes - zooms) > 0.01 * zooms):
        # the stored matrix contradicts the voxel sizes (seen in ACDC): keep its axis signs
        signs = np.sign(np.diag(image.affine)[:3]); signs[signs == 0] = 1
        affine = np.diag(list(signs * zooms) + [1.0])
        affine[:3, 3] = image.affine[:3, 3]
        image = _nifti(np.asanyarray(image.dataobj), affine)
    if image.header.get_xyzt_units()[0] != 'mm':
        image = _nifti(np.asanyarray(image.dataobj), image.affine)   # unknown units: read as mm
    return image


def read_image(source):
    """Any supported source -> 3D NIfTI image in mm (not yet canonical)."""
    source = as_source(source)
    path = Path(source.path)
    if path.is_dir():
        return read_dicom_series(path)
    suffix = _suffix(path)
    if suffix in RASTER:
        return read_raster(path, source.spacing_mm)
    if suffix in META:
        image = read_metaimage(path, source.colour_planes, source.channel)
    else:
        from sinus_vlm.ct_io import load_image
        image = load_image(path)
    image = _fix_nifti(image, source.channel)
    if source.spacing_mm is not None and suffix not in RASTER:
        spacing = (source.spacing_mm, source.spacing_mm) if np.ndim(source.spacing_mm) == 0 else source.spacing_mm
        affine = image.affine.copy()
        for axis, value in zip((1, 0), spacing):       # (row, col) -> y, x axis lengths
            affine[:3, axis] *= float(value) / max(1e-9, np.linalg.norm(affine[:3, axis]))
        image = _nifti(np.asanyarray(image.dataobj), affine)
    return image


def to_volume(image):
    """A sinus_vlm ``Volume`` from a NIfTI image, without the CT-specific intensity repair."""
    from sinus_vlm.core import Volume
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-9:
        raise ValueError('Invalid spatial affine.')
    canonical = nib.as_closest_canonical(image)
    data = canonical.get_fdata(dtype=np.float32)
    data[~np.isfinite(data)] = 0.0
    spacing = nib.affines.voxel_sizes(canonical.affine)
    stride = np.maximum(1, np.rint(1.0 / spacing).astype(int))
    return Volume(image, canonical, data, spacing, stride, data[::stride[0], ::stride[1], ::stride[2]], 0.0)


def canonical_labels(image, scan):
    """Integer label array of a reference image, in the scan's canonical grid."""
    data = np.asanyarray(nib.as_closest_canonical(image).dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim == 2:
        data = data[:, :, None]
    if data.shape != tuple(scan.shape):
        raise ValueError(f'Reference shape {data.shape} differs from the scan {tuple(scan.shape)}.')
    data = np.rint(data) if data.dtype.kind == 'f' else data
    low, high = (int(data.min()), int(data.max())) if data.size else (0, 0)
    dtype = np.uint8 if 0 <= low and high <= 255 else np.int16 if -32768 <= low and high <= 32767 else np.int32
    return data.astype(dtype, copy=False)                # large label grids (1024 x 1024 x 202) add up quickly


def robust_scale(data, low_pct=1.0, high_pct=99.0):
    """Percentiles of the non-background values: (low, high, background fraction).

    Background = the single most frequent darkest value (zero padding of MR, black
    outside an ultrasound sector); it is left out so it cannot pull the low end.
    """
    sample = data[::max(1, data.shape[0] // 128), ::max(1, data.shape[1] // 128), :].ravel()
    sample = sample[np.isfinite(sample)]
    floor = sample.min()
    background = float(np.mean(sample <= floor))
    values = sample[sample > floor] if background > 0.05 and np.any(sample > floor) else sample
    low, high = np.percentile(values, [low_pct, high_pct])
    return float(low), float(high), background
