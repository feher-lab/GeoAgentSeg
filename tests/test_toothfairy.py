import csv
import json

import nibabel as nib
import numpy as np

from sinus_vlm.evaluation import find_cases, load_ground_truth
from sinus_vlm.external import toothfairy


def _case(root, name, *, cut=False, small=False):
    ct = np.full((40, 30, 30), -1000, np.int16); ct[2:38, 2:28, 2:28] = 50
    label = np.zeros(ct.shape, np.uint8)
    label[5:12, 10:18, 8:16] = 5                       # smaller x = patient left (identity affine)
    label[28:35, 10:18, 8:16 if not cut else 30] = 6   # cut: reaches the top face
    label[18:22, 2:6, 2:6] = 1                         # jaw, must be dropped
    if small:
        label[label == 5] = 0; label[5:6, 10:11, 8:9] = 5
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    nib.save(nib.Nifti1Image(ct, affine), str(root / 'imagesTr' / f'{name}_0000.nii.gz'))
    nib.save(nib.Nifti1Image(label, affine), str(root / 'labelsTr' / f'{name}.nii.gz'))


def test_prepare_keeps_only_complete_maxillary_sinuses(tmp_path, monkeypatch):
    src = tmp_path / 'tf'; (src / 'imagesTr').mkdir(parents=True); (src / 'labelsTr').mkdir()
    for i in range(6):
        _case(src, f'ToothFairy3P_{i:03d}')
    _case(src, 'ToothFairy3P_100', cut=True)
    _case(src, 'ToothFairy3P_101', small=True)
    monkeypatch.setattr(toothfairy, 'MIN_ML', 0.3)
    out = tmp_path / 'out'
    manifest = toothfairy.prepare(src, out, count=4, seed=1, progress=lambda *_: None)
    assert manifest['eligible'] == 6 and manifest['chosen'] == 4 and not manifest['filled_with_cut_cases']
    rows = {r['case']: r for r in csv.DictReader((out / 'screening.csv').open(encoding='utf-8-sig'))}
    assert rows['ToothFairy3P_100']['reason'] == 'right sinus cut by the field of view'
    assert 'left sinus <' in rows['ToothFairy3P_101']['reason']
    cases = find_cases(out, dedupe=False)
    assert len(cases) == 4
    gt = load_ground_truth(cases[0]['label'], cases[0]['image'])
    assert gt.masks['left'].sum() == 7 * 8 * 8 and gt.masks['right'].sum() == 7 * 8 * 8
    assert set(np.unique(np.asanyarray(nib.load(str(cases[0]['label'])).dataobj))) == {0, 1, 2}
    again = toothfairy.prepare(src, out, count=4, seed=1, progress=lambda *_: None)    # reproducible
    assert again['cases'] == manifest['cases']
    import pytest
    with pytest.raises(ValueError, match='only 6 of 8'):
        toothfairy.prepare(src, tmp_path / 'out2', count=7, seed=1, progress=lambda *_: None)
    filled = toothfairy.prepare(src, tmp_path / 'out2', count=7, seed=1, allow_cut=True, progress=lambda *_: None)
    assert filled['filled_with_cut_cases'] == 1 and 'ToothFairy3P_100' in filled['cases']
