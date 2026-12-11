"""ToothFairy3 (CBCT) -> external validation set with the maxillary sinuses only.

    python -m sinus_vlm.external.toothfairy --source ToothFairy3_v01 --out ToothFairy3_Sinus100

1. SCREEN every label file: voxels of "Left Maxillary Sinus" (5) and "Right Maxillary
   Sinus" (6), their volume in mL, whether each sinus touches the edge of the field of view
   (a dental CBCT often cuts the top of the sinus off), and whether label 5 really lies on
   the patient's left (smaller RAS x) - written to ``screening.csv``.
2. ELIGIBLE = both sinuses present, each at least MIN_ML, neither touching the edge of the
   volume. If fewer than ``count`` cases qualify the script stops (screening.csv is kept);
   ``--allow-cut`` fills up with the least-cut cases instead and the manifest says so.
3. RANDOM ``count`` cases from the eligible ones (fixed seed, so the set can be rebuilt).
4. WRITE ``images/<case>.nii.gz`` (the original CBCT, copied unchanged) and
   ``labels/<case>.nii.gz`` (1 = left maxillary sinus, 2 = right, everything else 0; same
   geometry as the image), plus ``cases.csv`` and ``manifest.json`` (seed, criteria, source).

The result has the same layout as NasalSeg, so every benchmark script works on it with
``--dataset ToothFairy3_Sinus100``. Nothing in the source folder is changed.
"""
import argparse
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LEFT, RIGHT = 5, 6                # ToothFairy3 dataset.json
MIN_ML = 3.0
SEED = 20261113
FIELDS = ['case', 'image', 'label', 'spacing_mm', 'shape', 'left_ml', 'right_ml', 'left_edge_voxels',
          'right_edge_voxels', 'left_is_patient_left', 'eligible', 'reason']


def _image_for(label_path, image_dir):
    case = label_path.name[:-len('.nii.gz')]
    for name in (f'{case}_0000.nii.gz', f'{case}.nii.gz'):
        if (image_dir / name).exists():
            return image_dir / name
    return None


def _edge_voxels(mask):
    """Label voxels on the six faces of the volume (> 0 = the sinus is cut by the field of view)."""
    return int(sum(np.count_nonzero(face) for face in (
        mask[0], mask[-1], mask[:, 0], mask[:, -1], mask[:, :, 0], mask[:, :, -1])))


def screen(label_path, image_path):
    image = nib.load(str(label_path))
    data = np.asanyarray(image.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    spacing = [round(float(v), 4) for v in image.header.get_zooms()[:3]]
    voxel_ml = float(np.prod(spacing)) / 1000.0
    row = dict(case=label_path.name[:-len('.nii.gz')], image=str(image_path) if image_path else '', label=str(label_path),
               spacing_mm='x'.join(map(str, spacing)), shape='x'.join(map(str, data.shape)))
    sides = {}
    for name, value in (('left', LEFT), ('right', RIGHT)):
        mask = data == value
        count = int(np.count_nonzero(mask))
        row[f'{name}_ml'] = round(count * voxel_ml, 2)
        row[f'{name}_edge_voxels'] = _edge_voxels(mask) if count else 0
        if count:
            sides[name] = nib.affines.apply_affine(image.affine, np.argwhere(mask[::2, ::2, ::2]).mean(axis=0) * 2)[0]
    row['left_is_patient_left'] = (bool(sides['left'] < sides['right']) if len(sides) == 2 else '')
    reasons = []
    if not image_path:
        reasons.append('no image')
    for name in ('left', 'right'):
        if row[f'{name}_ml'] < MIN_ML:
            reasons.append(f'{name} sinus < {MIN_ML:g} mL')
        elif row[f'{name}_edge_voxels']:
            reasons.append(f'{name} sinus cut by the field of view')
    row['eligible'] = not reasons
    row['reason'] = '; '.join(reasons)
    return row


def choose(rows, count, seed, allow_cut=False):
    eligible = sorted((r for r in rows if r['eligible']), key=lambda r: r['case'])
    rng = random.Random(seed)
    if len(eligible) >= count:
        return sorted(rng.sample(eligible, count), key=lambda r: r['case']), 0
    if not allow_cut:
        raise ValueError(f'only {len(eligible)} of {len(rows)} cases have both maxillary sinuses complete in the field of view '
                         f'(need {count}); see screening.csv. Use --allow-cut to fill up with cut sinuses (not a full-sinus test).')
    # Not enough complete cases: fill with the least-cut ones (both sinuses present).
    rest = sorted((r for r in rows if not r['eligible'] and r['image']
                   and r['left_ml'] >= MIN_ML and r['right_ml'] >= MIN_ML),
                  key=lambda r: (r['left_edge_voxels'] + r['right_edge_voxels'], r['case']))
    extra = rest[:count - len(eligible)]
    return sorted(eligible + extra, key=lambda r: r['case']), len(extra)


def write_case(row, out):
    case = row['case']
    shutil.copyfile(row['image'], out / 'images' / f'{case}.nii.gz')
    source = nib.load(row['label'])
    data = np.asanyarray(source.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    label = np.zeros(data.shape, np.uint8)
    label[data == LEFT] = 1
    label[data == RIGHT] = 2
    header = source.header.copy()
    header.set_data_dtype(np.uint8)
    image = nib.Nifti1Image(label, source.affine, header)
    image.header.set_slope_inter(1, 0)
    nib.save(image, str(out / 'labels' / f'{case}.nii.gz'))


def prepare(source, out, *, count=100, seed=SEED, allow_cut=False, progress=print):
    source, out = Path(source), Path(out)
    label_dir, image_dir = source / 'labelsTr', source / 'imagesTr'
    if not label_dir.is_dir() or not image_dir.is_dir():
        raise ValueError(f'{source} must contain imagesTr/ and labelsTr/ (the ToothFairy3 download, unzipped).')
    out.mkdir(parents=True, exist_ok=True)
    screening = out / 'screening.csv'
    done = {}
    if screening.exists():                 # resume: files already screened are not read again
        done = {r['case']: r for r in csv.DictReader(screening.open(encoding='utf-8-sig'))}
        for r in done.values():
            r['eligible'] = r['eligible'] == 'True'
            for key in ('left_ml', 'right_ml'):
                r[key] = float(r[key])
            for key in ('left_edge_voxels', 'right_edge_voxels'):
                r[key] = int(r[key])
    labels = sorted(label_dir.glob('*.nii.gz'))
    rows, started = [], time.perf_counter()
    for index, path in enumerate(labels, 1):
        case = path.name[:-len('.nii.gz')]
        if case in done:
            rows.append(done[case])
            continue
        try:
            rows.append(screen(path, _image_for(path, image_dir)))
        except Exception as error:         # one unreadable file must not stop the screening
            rows.append(dict(case=case, image='', label=str(path), spacing_mm='', shape='', left_ml=0.0, right_ml=0.0,
                             left_edge_voxels=0, right_edge_voxels=0, left_is_patient_left='', eligible=False,
                             reason=f'unreadable: {type(error).__name__}'))
        if index % 20 == 0 or index == len(labels):
            progress(f'screened {index}/{len(labels)} ({time.perf_counter() - started:.0f} s)')
            with screening.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS); writer.writeheader(); writer.writerows(rows)
    with screening.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS); writer.writeheader(); writer.writerows(rows)
    chosen, filled = choose(rows, count, seed, allow_cut)
    (out / 'images').mkdir(exist_ok=True); (out / 'labels').mkdir(exist_ok=True)
    for index, row in enumerate(chosen, 1):
        if not ((out / 'images' / f"{row['case']}.nii.gz").exists() and (out / 'labels' / f"{row['case']}.nii.gz").exists()):
            write_case(row, out)
        if index % 10 == 0 or index == len(chosen):
            progress(f'written {index}/{len(chosen)}')
    with (out / 'cases.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS); writer.writeheader(); writer.writerows(chosen)
    eligible = sum(1 for r in rows if r['eligible'])
    groups = {}
    for r in chosen:
        prefix = r['case'].split('_')[0]
        groups[prefix] = groups.get(prefix, 0) + 1
    mirrored = [r['case'] for r in chosen if str(r['left_is_patient_left']) == 'False']
    manifest = dict(
        source='ToothFairy3 (https://ditto.ing.unimore.it/toothfairy3), CBCT, licence CC BY-NC-SA / CC-BY-SA 4.0 (see dataset.json)',
        source_folder=str(source.resolve()), screened=len(rows), eligible=eligible, chosen=len(chosen),
        filled_with_cut_cases=filled, seed=seed, random_selection='random.Random(seed).sample over the eligible cases sorted by name',
        criteria=dict(labels={'left maxillary sinus': LEFT, 'right maxillary sinus': RIGHT}, min_volume_ml=MIN_ML,
                      field_of_view='neither sinus label touches a face of the volume'),
        output_labels={'1': 'left maxillary sinus', '2': 'right maxillary sinus'},
        images='original CBCT volumes copied unchanged', chosen_per_subset=groups,
        left_label_not_on_patient_left=mirrored,
        cases=[r['case'] for r in chosen])
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    progress(f'{eligible} of {len(rows)} cases eligible; {len(chosen)} chosen (seed {seed})'
             + (f'; {filled} of them cut by the field of view (not enough complete cases)' if filled else '')
             + f'; per subset: {groups}')
    if mirrored:
        progress(f'WARNING: in {len(mirrored)} chosen cases label 5 ("Left") is not on the patient left: '
                 + ', '.join(mirrored[:10]) + ' - the benchmark assigns sides by position, so this is only reported.')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description='ToothFairy3 -> 100 random cases with the maxillary sinuses only.')
    parser.add_argument('--source', default=str(ROOT / 'ToothFairy3_v01'))
    parser.add_argument('--out', default=str(ROOT / 'ToothFairy3_Sinus100'))
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--allow-cut', action='store_true', help='fill up with sinuses cut by the field of view')
    args = parser.parse_args(argv)
    try:
        prepare(args.source, args.out, count=args.count, seed=args.seed, allow_cut=args.allow_cut)
    except (OSError, ValueError) as error:
        print('Preparation stopped: ' + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
