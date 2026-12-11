"""Save results to local files in the format the user asks for.

Used from the conversation ("save the mask as NRRD", "export the left sinus as STL to
D:\\out", "保存测量结果为 csv"). ``parse_request`` understands the request with rules
(no model call); ``save`` writes the files and returns what was written.

What can be saved
- mask          : .nii.gz (default), .nii, .nrrd   - the current (possibly edited) mask
- surface       : .stl (default), .ply, .obj       - smoothed mesh per side, from the current mask
- measurements  : .csv (default), .json            - volumes and, when available, accuracy
- summary       : .txt (default), .md              - the clinical summary shown in the conversation
- conversation  : .md (default), .txt              - the whole conversation of this case

Default folder: ``exports/<case>_<time>/`` in the project. A folder named in the request
is used instead (created if needed). Nothing outside the chosen folder is touched and
existing files are never overwritten (a number is appended).
"""
import csv
import gzip
import io
import json
import re
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'exports'
FORMATS = {'mask': ('nii.gz', 'nii', 'nrrd'), 'surface': ('stl', 'ply', 'obj'),
           'measurements': ('csv', 'json'), 'summary': ('txt', 'md'), 'conversation': ('md', 'txt')}
VERB = re.compile(r'\b(save|export|download|write|store|dump)\b|保存|导出|下载|另存|存为|存成|输出', re.I)
KIND_WORDS = (('conversation', r'conversation|chat|dialog|transcript|对话|聊天|会话'),
              ('summary', r'summary|report|findings|impression|总结|报告|摘要|结论'),
              ('measurements', r'measure|volume|metric|number|dice|statistic|table|测量|体积|指标|数据|统计|表格'),
              ('surface', r'surface|mesh|model|3d|print|网格|模型|三维|表面|打印'),
              ('mask', r'mask|segmentation|label|分割|掩膜|掩码|标签'))
W = lambda word: rf'(?<![a-z]){word}(?![a-z])'       # word boundary that also works next to CJK text
FORMAT_WORDS = (('nii.gz', r'nii\.gz|nifti'), ('nii', W('nii') + r'(?!\.gz)'), ('nrrd', r'nrrd|slicer'), ('stl', W('stl')),
                ('ply', W('ply')), ('obj', W('obj')), ('csv', W('csv') + '|excel|表格'), ('json', W('json')),
                ('md', 'markdown|' + W('md')), ('txt', W('txt') + '|text file|文本'))
KIND_OF_FORMAT = {'nii.gz': 'mask', 'nii': 'mask', 'nrrd': 'mask', 'stl': 'surface', 'ply': 'surface', 'obj': 'surface',
                  'csv': 'measurements', 'json': 'measurements'}
PATH = re.compile(r'(?:[A-Za-z]:[\\/]|\\\\|~[\\/]|/)[^\s"\'，。；;]*|"[^"]+"|\'[^\']+\'')


def parse_request(text):
    """None, or dict(items=[(kind, format)], side, folder) for a save/export request."""
    if not VERB.search(text):
        return None
    folder = None
    match = PATH.search(text)
    if match:
        folder = match.group(0).strip('"\'')
        text = text.replace(match.group(0), ' ')
    low = text.lower()
    formats = [name for name, pattern in FORMAT_WORDS if re.search(pattern, low)]
    kinds = [name for name, pattern in KIND_WORDS if re.search(pattern, low)]
    items = []
    for fmt in formats:
        kind = KIND_OF_FORMAT.get(fmt) or next((k for k in kinds if fmt in FORMATS[k]), None)
        if kind:
            items.append((kind, fmt))
    if re.search(r'\b(everything|all files|all results)\b|全部|所有', low):
        kinds = list(FORMATS)
    for kind in kinds:
        if not any(k == kind for k, _ in items):
            items.append((kind, FORMATS[kind][0]))
    if not items:
        items = [('mask', 'nii.gz')]
    side = 'left' if re.search(r'\bleft\b|左', low) and not re.search(r'\bright\b|右', low) else \
        'right' if re.search(r'\bright\b|右', low) and not re.search(r'\bleft\b|左', low) else None
    return dict(items=items, side=side, folder=folder)


def _free(path):
    """A path that does not exist yet (name, name_2, name_3 ...)."""
    path = Path(path)
    if not path.exists():
        return path
    suffix = ''.join(path.suffixes[-2:]) if path.name.endswith('.nii.gz') else path.suffix
    stem = path.name[:-len(suffix)] if suffix else path.name
    for number in range(2, 1000):
        candidate = path.with_name(f'{stem}_{number}{suffix}')
        if not candidate.exists():
            return candidate
    raise OSError('Too many files with this name.')


def write_nrrd(image, path):
    """Minimal gzip NRRD (label map) with the same geometry as the NIfTI image."""
    data = np.asarray(image.dataobj).astype(np.uint8)
    affine = image.affine
    directions = ' '.join('(' + ','.join(f'{v:.9g}' for v in affine[:3, axis]) + ')' for axis in range(3))
    header = ('NRRD0004\ntype: uint8\ndimension: 3\nspace: right-anterior-superior\n'
              f'sizes: {data.shape[0]} {data.shape[1]} {data.shape[2]}\nspace directions: {directions}\n'
              'kinds: domain domain domain\nendian: little\nencoding: gzip\n'
              'space origin: (' + ','.join(f'{v:.9g}' for v in affine[:3, 3]) + ')\n\n')
    with open(path, 'wb') as handle:
        handle.write(header.encode('ascii'))
        handle.write(gzip.compress(data.tobytes(order='F'), compresslevel=5))


def _measurements(job_dir):
    try:
        metrics = json.loads((Path(job_dir) / 'metrics.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        metrics = {}
    rows = []
    accuracy = ((metrics.get('accuracy') or {}).get('final') or {}).get('sides') or {}
    for side in ('left', 'right'):
        volume = (metrics.get('volumes_ml') or {}).get(side)
        row = dict(side=side, volume_ml=volume)
        for key in ('dice', 'hd95_mm', 'gt_ml', 'precision', 'recall'):
            if key in (accuracy.get(side) or {}):
                row[key] = accuracy[side][key]
        rows.append(row)
    return rows, metrics


def save(items, *, mask_path, job_dir, case_name, folder=None, side=None, history=None):
    """Write the requested files. Returns dict(folder, files=[dict(kind, format, path, bytes)], skipped=[...])."""
    target = Path(folder).expanduser() if folder else ROOT / f"{Path(case_name).name.split('.')[0]}_{datetime.now():%Y%m%d_%H%M%S}"
    target.mkdir(parents=True, exist_ok=True)
    base = Path(case_name).name.split('.')[0] or 'case'
    written, skipped = [], []

    def done(kind, fmt, path):
        written.append(dict(kind=kind, format=fmt, path=str(path), name=path.name, bytes=path.stat().st_size))

    image = nib.load(str(mask_path))
    for kind, fmt in items:
        if fmt not in FORMATS.get(kind, ()):
            skipped.append(dict(kind=kind, format=fmt, reason='format not available for this kind'))
            continue
        if kind == 'mask':
            data = np.asarray(image.dataobj).astype(np.uint8)
            if side:
                data = np.where(data == {'left': 1, 'right': 2}[side], data, 0).astype(np.uint8)
            out = nib.Nifti1Image(data, image.affine, image.header)
            path = _free(target / f"{base}_maxillary_mask{'_' + side if side else ''}.{fmt}")
            if fmt == 'nrrd':
                write_nrrd(nib.as_closest_canonical(out), path)
            else:
                nib.save(out, str(path))
            done(kind, fmt, path)
        elif kind == 'surface':
            from .visuals import side_mesh
            canonical = nib.as_closest_canonical(image)
            data = np.asarray(canonical.dataobj).astype(np.uint8)
            spacing = nib.affines.voxel_sizes(canonical.affine)
            for name, label in (('left', 1), ('right', 2)):
                if side and name != side:
                    continue
                mesh = side_mesh(data, label, canonical.affine, spacing)
                if mesh is None:
                    skipped.append(dict(kind=kind, format=fmt, reason=f'no {name} sinus in the mask'))
                    continue
                path = _free(target / f'{base}_{name}_maxillary.{fmt}')
                mesh.export(str(path))
                done(kind, fmt, path)
        elif kind == 'measurements':
            rows, metrics = _measurements(job_dir)
            path = _free(target / f'{base}_measurements.{fmt}')
            if fmt == 'json':
                path.write_text(json.dumps(dict(case=case_name, sides=rows, warnings=metrics.get('warnings')),
                                           ensure_ascii=False, indent=2), encoding='utf-8')
            else:
                fields = sorted({k for r in rows for k in r}, key=lambda k: (k != 'side', k != 'volume_ml', k))
                buffer = io.StringIO()
                writer = csv.DictWriter(buffer, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
                path.write_text(buffer.getvalue(), encoding='utf-8-sig')
            done(kind, fmt, path)
        elif kind in ('summary', 'conversation'):
            entries = history.entries() if history is not None else []
            if kind == 'summary':
                reports = [e['content'] for e in entries if e.get('kind') == 'report']
                if not reports:
                    skipped.append(dict(kind=kind, format=fmt, reason='no clinical summary yet'))
                    continue
                text = f'{case_name}\n\n{reports[-1]}\n\nResearch use only; requires physician review.\n'
            else:
                who = {'user': 'Physician', 'assistant': 'Assistant'}
                lines = [f"# Conversation - {case_name}", '']
                for e in entries:
                    stamp = str(e.get('time_utc', ''))[:16].replace('T', ' ')
                    lines += [f"**{who.get(e.get('role'), e.get('role'))}** ({stamp} UTC)", '', str(e.get('content', '')), '']
                text = '\n'.join(lines)
            if fmt == 'txt':
                text = text.replace('**', '').replace('# ', '')
            path = _free(target / f'{base}_{kind}.{fmt}')
            path.write_text(text, encoding='utf-8')
            done(kind, fmt, path)
    return dict(folder=str(target), files=written, skipped=skipped)
