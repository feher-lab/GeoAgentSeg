import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from sinus_vlm import doctor_iterations as iterations
from sinus_vlm import physician_memory as memory
from sinus_vlm.core import load_volume
from sinus_vlm.refinement_ops import validate_refined_mask
from sinus_vlm.quality import sha256_file


def result(tmp_path):
    shape = (32, 25, 21)
    mask = np.zeros(shape, np.uint8); mask[5:12, 8:15, 6:13] = 1
    data = np.full(shape, -800, np.float32); data[5, 8:15, 6:13] = -350
    affine = np.diag([.4, .4, .4, 1])
    ct = tmp_path / 'synthetic.nii.gz'
    img = nib.Nifti1Image(data, affine); img.header.set_xyzt_units('mm'); nib.save(img, ct)
    directory = tmp_path / 'result'; directory.mkdir()
    img = nib.Nifti1Image(mask, affine); img.header.set_xyzt_units('mm')
    nib.save(img, directory / 'maxillary_mask.nii.gz')
    (directory / 'status.json').write_text(json.dumps({'status': 'completed'}))
    (directory / 'report.json').write_text(json.dumps({'intensity_offset': 0, 'threshold_working_intensity': -300}))
    (directory / 'input_quality.json').write_text(json.dumps({'input_sha256': sha256_file(ct), 'input_path': str(ct)}))
    return directory, ct


def prepare(directory, ct, memory_root, **kw):
    return iterations.prepare_iteration(directory, ct, 'dr_test', side='left', option=kw.get('option', 'tight'),
        z_start=6, z_end=12, memory_root=memory_root)


def commit(directory, ct, memory_root, p):
    return iterations.commit_iteration(directory, ct, 'dr_test', p['proposal_id'], p['proposal_token'],
        confirmed=True, memory_root=memory_root)


def test_preview_does_not_learn_confirmation_revises_without_overwriting_baseline(tmp_path):
    directory, ct = result(tmp_path); mem = tmp_path / 'memory'
    before = sha256_file(directory / 'maxillary_mask.nii.gz')
    p = prepare(directory, ct, mem)
    assert p['changed_voxels'] > 0
    assert Path(p['preview_difference']).is_file()
    assert memory.snapshot('dr_test', root=mem)['event_count'] == 0
    with pytest.raises(ValueError, match='确认'):
        iterations.commit_iteration(directory, ct, 'dr_test', p['proposal_id'], p['proposal_token'], memory_root=mem)
    revision = commit(directory, ct, mem, p)
    assert revision['commercial_anatomy_review'] == 'not_rerun'
    assert memory.snapshot('dr_test', root=mem)['event_count'] == 1
    assert memory.snapshot('dr_test', root=mem)['style_bias'] == 0
    assert sha256_file(directory / 'maxillary_mask.nii.gz') == before
    assert commit(directory, ct, mem, p) == revision  # double click is idempotent
    assert memory.snapshot('dr_test', root=mem)['event_count'] == 1
    p2 = prepare(directory, ct, mem, option='relaxed')
    commit(directory, ct, mem, p2)
    state = iterations.current_revision(directory, 'dr_test')
    volume = load_volume(ct)
    baseline = iterations._mask(volume, directory / 'maxillary_mask.nii.gz')
    current = iterations._mask(volume, state['mask_path'])
    validate_refined_mask(volume, baseline, current)
    assert memory.snapshot('dr_test', root=mem)['contexts']['general']['unique_cases'] == 1
    destination = iterations.build_revision_model(directory, 'dr_test', ct_path=ct)
    assert (destination / 'model_3d.html').is_file()
    assert (destination / 'left_maxillary.stl').is_file()
    iterations.undo_iteration(directory, ct, 'dr_test', expected_revision_id=p2['proposal_id'],
                              confirmed=True, memory_root=mem)
    state = iterations.current_revision(directory, 'dr_test')
    assert state['current_revision_id'] == p['proposal_id']
    assert memory.snapshot('dr_test', root=mem)['contexts']['general']['preferred_option'] is None
    assert memory.snapshot('dr_test', root=mem)['contexts']['general']['preference_probabilities']['tight'] > .2
    assert (destination / 'mask.nii.gz').is_file()  # undo never deletes the revision


def test_stale_preview_cannot_overwrite_new_revision(tmp_path):
    directory, ct = result(tmp_path); mem = tmp_path / 'memory'
    old = prepare(directory, ct, mem)
    newer = prepare(directory, ct, mem, option='keep')
    commit(directory, ct, mem, newer)
    with pytest.raises(ValueError, match='过期'):
        commit(directory, ct, mem, old)


def test_local_preview_intersects_a_real_edit_instead_of_midline_background(tmp_path, monkeypatch):
    from sinus_vlm import refinement_agents
    shape=(36,25,21)
    before=np.zeros(shape,np.uint8)
    before[3:10,8:15,6:13]=1;before[25:32,8:15,6:13]=2
    after=before.copy();after[10,11,9]=1;after[24,11,9]=2
    volume=SimpleNamespace(data=np.full(shape,-800,np.float32),spacing=np.full(3,.4))
    centers={}
    def panel(volume,labels,axis,index,low,high,size):
        centers[axis]=index
        return Image.new('RGB',size)
    monkeypatch.setattr(refinement_agents,'_roi_image',panel)
    iterations._local_preview(volume,before,after,tmp_path/'preview.png',0,20)
    chosen=tuple(centers[a] for a in range(3))
    assert before[chosen]!=after[chosen]


@pytest.mark.parametrize('tamper', ['json', 'mask', 'preview', 'ct'])
def test_changed_artifacts_or_input_cannot_commit(tmp_path, tamper):
    directory, ct = result(tmp_path); mem = tmp_path / 'memory'
    p = prepare(directory, ct, mem)
    folder = Path(p['preview_after']).parent
    if tamper == 'json':
        with (folder / 'proposal.json').open('a') as stream: stream.write(' ')
    elif tamper == 'preview':
        with (folder / 'local_difference.png').open('ab') as stream: stream.write(b'changed')
    elif tamper == 'ct':
        image = nib.load(ct); data = image.get_fdata(); data[0, 0, 0] = 123
        nib.save(nib.Nifti1Image(data, image.affine, image.header), ct)
    else:
        path = folder / 'mask.nii.gz'; image = nib.load(path); values = np.asarray(image.dataobj).copy()
        values[0, 0, 0] = 1; nib.save(nib.Nifti1Image(values, image.affine, image.header), path)
    with pytest.raises(ValueError):
        commit(directory, ct, mem, p)
    assert memory.snapshot('dr_test', root=mem)['event_count'] == 0
