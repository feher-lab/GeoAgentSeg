"""Images shown to the model and saved for the reader: candidate sheets, option bands, previews.

Screen convention (same as the sinus pipeline): coronal and axial views show the
patient's left on the screen left; coronal and sagittal views have superior at the top.
A 2D picture (radiograph, ultrasound frame) is shown as it was stored, without
orientation letters, as the whole picture next to an enlarged crop around the candidate.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BACKGROUND = (15, 22, 32)
LABEL_COLORS = {1: (40, 210, 190), 2: (255, 148, 65), 3: (160, 130, 255), 4: (240, 220, 70),
                5: (255, 110, 170), 6: (110, 220, 110), 7: (90, 170, 255), 8: (230, 230, 230)}
BAND_COLORS = [(235, 70, 70), (255, 150, 40), (240, 220, 60), (110, 215, 90), (80, 150, 255),
               (190, 110, 240), (255, 120, 190), (150, 150, 150)]
EDGES = {2: ('L', 'R', 'A', 'P'), 1: ('L', 'R', 'S', 'I'), 0: ('P', 'A', 'S', 'I')}
AXIS_NAME = {0: 'Sagittal', 1: 'Coronal', 2: 'Axial'}


def is_picture(data):
    return data.shape[2] == 1


def slice_rgb(data, axis, index, spacing, labels=None, window=(-1000.0, 1000.0), size=(320, 280), colors=LABEL_COLORS,
              crop=None):
    """One slice as an RGB panel in physical proportions, with an optional label overlay.

    ``crop`` = ((lo0, hi0), (lo1, hi1)) limits the two in-plane axes (an enlarged view).
    """
    take = [slice(None)] * 3; take[axis] = int(index)
    remaining = [k for k in range(3) if k != axis]
    if crop is not None:
        for k, (lo, hi) in zip(remaining, crop):
            take[k] = slice(max(0, int(lo)), max(int(lo) + 1, int(hi)))
    plane = data[tuple(take)]
    low, high = window
    gray = np.uint8(np.clip((plane - low) / (high - low), 0, 1) * 255)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    if labels is not None:
        overlay = labels[tuple(take)]
        for label in np.unique(overlay):
            if label and int(label) in colors:
                where = overlay == label
                rgb[where] = (0.45 * rgb[where] + 0.55 * np.array(colors[int(label)])).astype(np.uint8)
    image = Image.fromarray(np.flipud(np.transpose(rgb, (1, 0, 2))))
    physical = np.array(plane.shape) * np.asarray(spacing)[remaining]
    factor = min(size[0] / physical[0], size[1] / physical[1])
    image = image.resize(tuple(np.maximum(1, np.rint(physical * factor).astype(int))))
    canvas = Image.new('RGB', size, BACKGROUND)
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    draw = ImageDraw.Draw(canvas)
    if axis == 2 and is_picture(data):
        return canvas
    left, right, top, bottom = EDGES[axis]
    draw.text((5, size[1] // 2), left, fill='white'); draw.text((size[0] - 14, size[1] // 2), right, fill='white')
    draw.text((size[0] // 2, 3), top, fill='white'); draw.text((size[0] // 2, size[1] - 16), bottom, fill='white')
    return canvas


def relation(c):
    """' | part of 12' or ' | whole of 14, 15': how a two-level option relates to the others."""
    if c.get('part_of') is not None:
        return f" | part of {c['part_of']}"
    if c.get('split_into'):
        return ' | whole of ' + ', '.join(map(str, c['split_into']))
    return ''


def candidate_sheets(grid, components, candidates, directory, axis=1, window=(-1000.0, 1000.0), triplanar=False):
    """Numbered sheets, four candidates per page.

    Primary sheets show three slices of the task's primary plane through each candidate
    (at 25/50/75 % of its extent); ``triplanar`` sheets show one axial, coronal and
    sagittal slice through its centre and are only sent after an uncertain first answer.
    """
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    paths = []
    shape = np.array(components.shape)
    for page in range((len(candidates) + 3) // 4):
        group = candidates[page * 4:(page + 1) * 4]
        canvas = Image.new('RGB', (960, len(group) * 322), BACKGROUND); draw = ImageDraw.Draw(canvas)
        for row, c in enumerate(group):
            highlight = np.isin(components, c.get('members') or [c['id']]).astype(np.uint8)
            lo = np.array(c['bbox_voxel'][0]) // grid.stride
            hi = np.minimum((np.array(c['bbox_voxel'][1]) - 1) // grid.stride, shape - 1)
            if is_picture(grid.data):
                margin = np.maximum(4, (hi - lo) // 2)
                crop = ((lo[0] - margin[0], hi[0] + margin[0] + 1), (lo[1] - margin[1], hi[1] + margin[1] + 1))
                draw.text((12, row * 322 + 8), f"Candidate {c['id']} | {c['volume_ml']:.3f}{relation(c)} | whole image and enlarged",
                          fill='white')
                canvas.paste(slice_rgb(grid.data, 2, 0, grid.spacing, highlight, window), (0, row * 322 + 34))
                canvas.paste(slice_rgb(grid.data, 2, 0, grid.spacing, highlight, window, crop=crop), (320, row * 322 + 34))
                continue
            if triplanar:
                centre = np.clip(np.rint(np.array(c['center_voxel']) / grid.stride).astype(int), 0, shape - 1)
                panels = [(k, int(centre[k])) for k in (2, 1, 0)]
                note = 'axial | coronal | sagittal through the centre'
            else:
                panels = [(axis, int(round(lo[axis] + f * (hi[axis] - lo[axis])))) for f in (.25, .5, .75)]
                note = f'{AXIS_NAME[axis].upper()} slices at 25 / 50 / 75 % of the candidate'
            draw.text((12, row * 322 + 8), f"Candidate {c['id']} | {c['volume_ml']:.2f} mL{relation(c)} | RAS mm {c['center_ras_mm']} | {note}",
                      fill='white')
            for col, (k, index) in enumerate(panels):
                canvas.paste(slice_rgb(grid.data, k, index, grid.spacing, highlight, window), (col * 320, row * 322 + 34))
        path = directory / f"{'candidates_triplanar' if triplanar else 'candidates'}_{page + 1:02d}.png"
        canvas.save(path); paths.append(path)
    return paths


def band_sheet(data, spacing, kept, bands, letters, path, axis=1, window=(-1000.0, 1000.0), title=''):
    """Nested alternatives on six slices: ``kept`` in teal, voxels removed first by option k in colour k.

    ``bands`` is an int array (0 = not removed by any option, k = first removed by the
    k-th letter); all arrays share one grid.
    """
    focus = np.argwhere(bands > 0) if np.any(bands > 0) else np.argwhere(kept)
    if not len(focus):
        return None
    lo, hi = int(focus[:, axis].min()), int(focus[:, axis].max())
    indices = sorted({int(round(lo + f * (hi - lo))) for f in (0.08, 0.25, 0.42, 0.58, 0.75, 0.92)})
    overlay = np.where(kept, 1, 0).astype(np.uint8)
    overlay[bands > 0] = bands[bands > 0] + 1
    colors = {1: LABEL_COLORS[1], **{k + 2: BAND_COLORS[k % len(BAND_COLORS)] for k in range(len(letters))}}
    canvas = Image.new('RGB', (960, 60 + 2 * 302), BACKGROUND); draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title, fill='white')
    x = 12
    draw.text((x, 30), 'kept by all', fill=LABEL_COLORS[1]); x += 96
    for k, letter in enumerate(letters):
        draw.text((x, 30), f'{letter} removes', fill=BAND_COLORS[k % len(BAND_COLORS)]); x += 92
    draw.text((x, 30), '(each option also removes the colours before it)', fill='white')
    for j, index in enumerate(indices):
        panel = slice_rgb(data, axis, index, spacing, overlay, window, colors=colors)
        ImageDraw.Draw(panel).text((8, 262), f'{AXIS_NAME[axis]} voxel {index}', fill='white')
        canvas.paste(panel, ((j % 3) * 320, 60 + (j // 3) * 302))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


def overlay_preview(scan, labelmap, path, window=(-1000.0, 1000.0)):
    """Axial / coronal / sagittal slices at 20, 50 and 80 % of the mask, for a quick look."""
    where = np.argwhere(labelmap > 0)
    if not len(where):
        return None
    lo, hi = where.min(axis=0), where.max(axis=0)
    if is_picture(scan.data):
        canvas = Image.new('RGB', (640, 310), BACKGROUND); draw = ImageDraw.Draw(canvas)
        margin = np.maximum(4, (hi - lo) // 4)
        crop = ((lo[0] - margin[0], hi[0] + margin[0] + 1), (lo[1] - margin[1], hi[1] + margin[1] + 1))
        canvas.paste(slice_rgb(scan.data, 2, 0, scan.spacing, labelmap, window), (0, 24))
        canvas.paste(slice_rgb(scan.data, 2, 0, scan.spacing, labelmap, window, crop=crop), (320, 24))
        draw.text((12, 6), 'whole image', fill='white'); draw.text((332, 6), 'enlarged around the mask', fill='white')
        canvas.save(path)
        return Path(path)
    canvas = Image.new('RGB', (960, 3 * 310), BACKGROUND); draw = ImageDraw.Draw(canvas)
    for row, fraction in enumerate((.2, .5, .8)):
        centre = np.rint(lo + (hi - lo) * fraction).astype(int)
        for col, axis in enumerate((2, 1, 0)):
            canvas.paste(slice_rgb(scan.data, axis, centre[axis], scan.spacing, labelmap, window), (col * 320, row * 310 + 24))
            draw.text((col * 320 + 12, row * 310 + 6), f'{AXIS_NAME[axis]} voxel {centre[axis]}', fill='white')
    canvas.save(path)
    return Path(path)
