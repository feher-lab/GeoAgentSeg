"""Saving files from the conversation in the format the user asks for."""
import gzip
import json

import nibabel as nib
import numpy as np

from sinus_vlm import exports
from sinus_vlm.ct_io import load_image


def test_requests_are_understood_in_english_and_chinese():
    p = exports.parse_request
    assert p('tighten the right medial wall') is None and p('how symmetric are they?') is None
    assert p('save the mask as nrrd') == dict(items=[('mask', 'nrrd')], side=None, folder=None)
    assert p('export the left sinus as STL to D:\\out')== dict(items=[('surface', 'stl')], side='left', folder='D:\\out')
    assert p('save stl and ply')['items'] == [('surface', 'stl'), ('surface', 'ply')]
    assert p('保存测量结果为 csv')['items'] == [('measurements', 'csv')]
    assert p('保存三维模型为obj')['items'] == [('surface', 'obj')] and p('导出右侧网格')['side'] == 'right'
    assert p('save everything to "C:\\My Data\\x"')['folder'] == 'C:\\My Data\\x'
    assert [k for k, _ in p('导出全部')['items']] == list(exports.FORMATS)
    assert p('download the conversation')['items'] == [('conversation', 'md')] and p('save')['items'] == [('mask', 'nii.gz')]


class History:
    def entries(self):
        return [dict(role='user', kind='text', content='start', time_utc='2026-11-10T10:00:00+00:00'),
                dict(role='assistant', kind='report', content='**Findings**\n\nBoth sinuses aerated.', time_utc='2026-11-10T10:01:00+00:00')]


def case(tmp_path):
    data = np.zeros((40, 40, 30), np.uint8)
    xx, yy, zz = np.ogrid[:40, :40, :30]
    data[(xx - 12) ** 2 + (yy - 20) ** 2 + (zz - 15) ** 2 <= 49] = 1
    data[(xx - 28) ** 2 + (yy - 20) ** 2 + (zz - 15) ** 2 <= 49] = 2
    image = nib.Nifti1Image(data, np.diag([0.5, 0.5, 1.0, 1])); image.header.set_xyzt_units('mm')
    job = tmp_path / 'job'; (job / 'result').mkdir(parents=True)
    nib.save(image, job / 'result' / 'maxillary_mask.nii.gz')
    (job / 'metrics.json').write_text(json.dumps(dict(volumes_ml=dict(left=1.2, right=1.3))))
    return job, job / 'result' / 'maxillary_mask.nii.gz', data


def test_every_kind_is_written_in_the_requested_format_and_nothing_is_overwritten(tmp_path):
    job, mask, data = case(tmp_path)
    target = tmp_path / 'my exports'
    items = [('mask', 'nii.gz'), ('mask', 'nrrd'), ('surface', 'stl'), ('surface', 'obj'), ('measurements', 'csv'),
             ('measurements', 'json'), ('summary', 'txt'), ('conversation', 'md'), ('mask', 'stl')]
    result = exports.save(items, mask_path=mask, job_dir=job, case_name='P004_img.nrrd', folder=target, history=History())
    names = sorted(f['name'] for f in result['files'])
    assert names == ['P004_img_conversation.md', 'P004_img_left_maxillary.obj', 'P004_img_left_maxillary.stl',
                     'P004_img_maxillary_mask.nii.gz', 'P004_img_maxillary_mask.nrrd', 'P004_img_measurements.csv',
                     'P004_img_measurements.json', 'P004_img_right_maxillary.obj', 'P004_img_right_maxillary.stl',
                     'P004_img_summary.txt']
    assert result['skipped'] == [dict(kind='mask', format='stl', reason='format not available for this kind')]
    assert all((target / n).stat().st_size > 0 for n in names)
    back = load_image(target / 'P004_img_maxillary_mask.nrrd')                 # the NRRD keeps labels and geometry
    assert np.array_equal(np.asarray(back.dataobj), data) and np.allclose(nib.affines.voxel_sizes(back.affine), [0.5, 0.5, 1.0])
    assert 'left,1.2' in (target / 'P004_img_measurements.csv').read_text(encoding='utf-8-sig')
    assert 'Both sinuses aerated' in (target / 'P004_img_summary.txt').read_text() and '**' not in (target / 'P004_img_summary.txt').read_text()
    again = exports.save([('mask', 'nii.gz')], mask_path=mask, job_dir=job, case_name='P004_img.nrrd', folder=target)
    assert again['files'][0]['name'] == 'P004_img_maxillary_mask_2.nii.gz'


def test_one_side_only_and_default_folder(tmp_path, monkeypatch):
    job, mask, _ = case(tmp_path)
    monkeypatch.setattr(exports, 'ROOT', tmp_path / 'exports')
    result = exports.save([('mask', 'nii'), ('surface', 'ply')], mask_path=mask, job_dir=job, case_name='P004_img.nrrd', side='right')
    assert str(tmp_path / 'exports') in result['folder'] and sorted(f['name'] for f in result['files']) == [
        'P004_img_maxillary_mask_right.nii', 'P004_img_right_maxillary.ply']
    saved = np.asarray(nib.load(result['files'][0]['path']).dataobj)
    assert set(np.unique(saved)) == {0, 2}
