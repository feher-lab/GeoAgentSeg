"""CT/label volume input for NIfTI and NRRD, returned as RAS NIfTI images.

NRRD support is a small, dependency-free reader for attached-header 3D volumes
(``.nrrd``) with raw or gzip encoding, as written by 3D Slicer / pynrrd (for
example the NasalSeg dataset). The NRRD world space (LPS, RAS or LAS) and the
``space directions``/``space origin`` are converted to a RAS NIfTI affine, so all
downstream code (orientation, millimetre geometry, exported masks) is unchanged.
"""
import gzip
from pathlib import Path
import re

import nibabel as nib
import numpy as np

SUFFIXES = ('.nii', '.nii.gz', '.nrrd')
_TYPES = {
    'int8': 'i1', 'signed char': 'i1', 'int8_t': 'i1', 'uchar': 'u1', 'unsigned char': 'u1', 'uint8': 'u1',
    'uint8_t': 'u1', 'short': 'i2', 'short int': 'i2', 'signed short': 'i2', 'signed short int': 'i2',
    'int16': 'i2', 'int16_t': 'i2', 'ushort': 'u2', 'unsigned short': 'u2', 'unsigned short int': 'u2',
    'uint16': 'u2', 'uint16_t': 'u2', 'int': 'i4', 'signed int': 'i4', 'int32': 'i4', 'int32_t': 'i4',
    'uint': 'u4', 'unsigned int': 'u4', 'uint32': 'u4', 'uint32_t': 'u4', 'float': 'f4', 'double': 'f8',
}
# Sign flips that map each NRRD world space to RAS.
_SPACES = {'left-posterior-superior': (-1, -1, 1), 'lps': (-1, -1, 1),
           'right-anterior-superior': (1, 1, 1), 'ras': (1, 1, 1),
           'left-anterior-superior': (-1, 1, 1), 'las': (-1, 1, 1)}
MAX_HEADER_BYTES = 1 << 20


def is_supported(path):
    return Path(path).name.lower().endswith(SUFFIXES)


def _vector(text):
    if text.strip().lower() == 'none':
        return None
    values = re.findall(r'\(([^)]*)\)', text)
    return [[float(x) for x in item.split(',')] for item in values]


def read_nrrd_header(path):
    """Return (fields, data_offset). Only attached-data NRRD files are accepted."""
    with Path(path).open('rb') as stream:
        magic = stream.readline(64)
        if not magic.startswith(b'NRRD000'):
            raise ValueError('不是有效的 NRRD 文件。')
        fields, total = {}, len(magic)
        while True:
            line = stream.readline(65536)
            total += len(line)
            if total > MAX_HEADER_BYTES:
                raise ValueError('NRRD 头部过大。')
            if not line or line in (b'\n', b'\r\n'):
                break
            text = line.decode('latin-1').rstrip('\r\n')
            if text.startswith('#'):
                continue
            field_at, pair_at = text.find(': '), text.find(':=')
            if pair_at >= 0 and (field_at < 0 or pair_at < field_at):
                continue  # free-form key:=value metadata carries no geometry
            key, sep, value = text.partition(': ')
            if not sep:
                raise ValueError('NRRD 头部格式无效。')
            fields[key.strip().lower()] = value.strip()
        return fields, total


def read_nrrd(path):
    """Read a 3D attached NRRD; return (array in file axis order, affine_ras, fields)."""
    path = Path(path)
    fields, offset = read_nrrd_header(path)
    if 'data file' in fields or 'datafile' in fields:
        raise ValueError('暂不支持分离数据的 NRRD（.nhdr），请使用单文件 .nrrd。')
    dimension = int(fields.get('dimension', 0))
    sizes = [int(x) for x in fields.get('sizes', '').split()]
    if dimension != 3 or len(sizes) != 3 or min(sizes) < 1:
        raise ValueError('NRRD 必须是三维影像。')
    dtype_name = _TYPES.get(fields.get('type', '').lower())
    if dtype_name is None:
        raise ValueError(f"不支持的 NRRD 数据类型：{fields.get('type')!r}。")
    endian = '>' if fields.get('endian', 'little').lower() == 'big' else '<'
    dtype = np.dtype(endian + dtype_name) if dtype_name not in ('i1', 'u1') else np.dtype(dtype_name)
    space = fields.get('space', '').lower()
    if space not in _SPACES:
        raise ValueError(f'不支持的 NRRD 坐标空间：{space or "未声明"}（需要 LPS / RAS / LAS）。')
    units = fields.get('space units')
    if units and any(unit.strip('" ').lower() not in ('mm', 'millimeter', 'millimeters') for unit in units.split()):
        raise ValueError('NRRD 空间单位必须是毫米（mm）。')
    directions = _vector(fields.get('space directions', ''))
    if not directions or len(directions) != 3 or any(len(row) != 3 for row in directions):
        raise ValueError('NRRD 缺少三维 space directions。')
    origin = _vector(fields.get('space origin', '(0,0,0)'))
    origin = origin[0] if origin else [0.0, 0.0, 0.0]
    encoding = fields.get('encoding', 'raw').lower()
    with path.open('rb') as stream:
        stream.seek(offset)
        payload = stream.read()
    if encoding in ('gzip', 'gz'):
        payload = gzip.decompress(payload)
    elif encoding != 'raw':
        raise ValueError(f'不支持的 NRRD 编码：{encoding}（支持 raw / gzip）。')
    count = int(np.prod(sizes))
    needed = count * dtype.itemsize
    skip = int(fields.get('byte skip', 0))
    start = len(payload) - needed if skip == -1 else skip  # -1: data are the trailing bytes
    if start < 0 or len(payload) - start < needed:
        raise ValueError('NRRD 数据长度不足，文件可能不完整。')
    payload = payload[start:start + needed]
    array = np.frombuffer(payload, dtype=dtype, count=count).reshape(sizes, order='F')
    flips = np.array(_SPACES[space], dtype=float)
    affine = np.eye(4)
    affine[:3, :3] = (np.array(directions, dtype=float) * flips).T  # column i = axis i direction (RAS)
    affine[:3, 3] = np.array(origin, dtype=float) * flips
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-9:
        raise ValueError('NRRD 空间矩阵无效。')
    return array, affine, fields


def load_image(path):
    """Load NIfTI as-is, or NRRD converted to an equivalent RAS NIfTI image."""
    path = Path(path)
    if path.name.lower().endswith('.nrrd'):
        array, affine, _ = read_nrrd(path)
        image = nib.Nifti1Image(np.asarray(array).astype(array.dtype.newbyteorder('=')), affine)
        image.header.set_xyzt_units('mm')
        image.set_qform(affine, 1)
        image.set_sform(affine, 1)
        return image
    return nib.load(str(path))
