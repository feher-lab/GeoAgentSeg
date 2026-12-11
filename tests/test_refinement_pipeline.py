"""Bounded refinement runs before the final reviewer and cannot bypass its gate."""
import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage as ndi

from sinus_vlm import config, engine, refinement_agents, sinus_agents, vlm
from sinus_vlm.domain import CaseSelection
from sinus_vlm.pipeline import run
from test_pipeline import phantom


@pytest.fixture
def refinement_case(monkeypatch, tmp_path):
    fake_config = SimpleNamespace(api_key='synthetic-refinement-pipeline-secret')
    monkeypatch.setattr(config, 'load_api_config', lambda path=None: fake_config)
    def identify(candidates, images, api_config, **kwargs):
        return [dict(side='left' if item['center_voxel'][0] < 32 else 'right',
                     candidate_id=item['id']) for item in candidates], {'model': 'fake-identifier'}
    def forbid_network(*args, **kwargs):
        raise AssertionError('Integration tests must never contact paid APIs.')
    monkeypatch.setattr(vlm, 'select_with_vlm', identify)
    monkeypatch.setattr(vlm, 'post_json', forbid_network)
    initial = np.zeros((64, 64, 64), dtype=np.uint8)
    initial[12:25, 40:53, 10:23] = 1
    initial[40:51, 40:53, 10:23] = 2
    monkeypatch.setattr(engine, 'create_mask', lambda *args: initial.copy())
    return phantom(tmp_path), fake_config, initial


def refinement_audit(changed=0):
    return dict(workflow='boundary_then_continuous_slice_refinement',
        boundary={'assessment': 'synthetic local review'},
        coordinator={'assessment': 'synthetic continuity review'},
        change_statistics={'total_changed_voxels': changed}, coverage={'sampling_mm': 2.0},
        limitations=['Synthetic test; no accuracy conclusion'])


def passthrough_review(case, selection, mask, api_config):
    audit = dict(workflow='synthetic_maxillary_gate', accepted_sides=['left', 'right'],
                 rejected_sides=[], reviewer_provenance={}, limitations=[])
    return CaseSelection(selection.selections, dict(selection.provenance, agent_workflow=audit)), mask, audit


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def assert_no_export(output):
    for filename in ('maxillary_mask.nii.gz', 'model_3d.html', 'left_maxillary.stl',
                     'right_maxillary.stl', 'overlay.png', 'report.json'):
        assert not (output / filename).exists(), filename


def test_legal_shell_expansion_reaches_reviewer_and_export(monkeypatch, tmp_path, refinement_case):
    ct, fake_config, initial = refinement_case
    expanded_voxel = (13, 39, 15)
    sequence = []
    def refine(case, selection, mask, api_config, progress_callback=None):
        sequence.append('refinement')
        assert not (case.options.output / 'maxillary_mask.nii.gz').exists()
        assert np.array_equal(mask, initial)
        mask[expanded_voxel] = 1
        progress_callback(dict(phase='boundary_refining', progress=.72, message=fake_config.api_key))
        progress_callback(dict(phase='slice_coordinating', progress=.75, message=fake_config.api_key))
        audit = refinement_audit(1)
        return CaseSelection(selection.selections, dict(selection.provenance, refinement_workflow=audit)), mask, audit
    def review(case, selection, mask, api_config):
        sequence.append('review')
        assert mask[expanded_voxel] == 1
        assert (case.options.output / 'refinement_audit.json').exists()
        return passthrough_review(case, selection, mask, api_config)
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', refine)
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', review)
    output = tmp_path / 'expanded'
    snapshots = []
    report = run(ct, output, allow_upload=True, progress_callback=snapshots.append)
    assert sequence == ['refinement', 'review']
    assert [item['phase'] for item in snapshots][-5:] == [
        'boundary_refining', 'slice_coordinating', 'reviewing', 'exporting', 'completed']
    assert [item['progress'] for item in snapshots] == sorted(item['progress'] for item in snapshots)
    assert fake_config.api_key not in json.dumps(snapshots)
    saved = np.asarray(nib.load(output / 'maxillary_mask.nii.gz').dataobj)
    assert saved[expanded_voxel] == 1 and np.count_nonzero(saved != initial) == 1
    assert report['refinement_executed'] and report['refinement_applied'] and report['agent_reviewed']
    assert report['refinement_workflow']['change_statistics']['total_changed_voxels'] == 1
    assert read_json(output / 'selection.json')['provenance']['refinement_workflow']['workflow']


def test_final_reviewer_still_cannot_expand_refined_mask(monkeypatch, tmp_path, refinement_case):
    ct, _, _ = refinement_case
    def refine(case, selection, mask, api_config, progress_callback=None):
        mask[13, 39, 15] = 1
        return selection, mask, refinement_audit(1)
    def reviewer_adds(case, selection, mask, api_config):
        mask[14, 39, 15] = 1
        return passthrough_review(case, selection, mask, api_config)
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', refine)
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', reviewer_adds)
    output = tmp_path / 'reviewer_added'
    with pytest.raises(ValueError, match='add or relabel'):
        run(ct, output, allow_upload=True)
    assert read_json(output / 'status.json')['status'] == 'failed'
    assert_no_export(output)


@pytest.mark.parametrize('defect', ['far_add', 'non_air', 'core_delete', 'over_budget',
                                    'cross_side', 'new_label', 'bad_shape', 'changed_selection', 'swapped_candidates'])
def test_invalid_refinement_fails_before_final_review_or_export(monkeypatch, tmp_path, refinement_case, defect):
    ct, _, _ = refinement_case
    def corrupt(case, selection, mask, api_config, progress_callback=None):
        selected = [dict(item) for item in selection.selections]
        if defect == 'far_add':
            mask[0, 0, 0] = 1
        elif defect == 'non_air':
            mask[11, 45, 15] = 1
        elif defect == 'core_delete':
            mask[18, 46, 15] = 0
        elif defect == 'over_budget':
            for label in (1, 2):
                region = mask == label
                mask[region & ~ndi.binary_erosion(region)] = 0
        elif defect == 'cross_side':
            mask[12, 45, 15] = 2
        elif defect == 'new_label':
            mask[13, 39, 15] = 3
        elif defect == 'bad_shape':
            mask = mask[:-1]
        elif defect == 'changed_selection':
            selected.pop()
        elif defect == 'swapped_candidates':
            selected[0]['candidate_id'], selected[1]['candidate_id'] = selected[1]['candidate_id'], selected[0]['candidate_id']
        return CaseSelection(selected, selection.provenance), mask, refinement_audit()
    def forbidden_review(*args):
        raise AssertionError('Invalid boundary edits cannot reach the final reviewer.')
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', corrupt)
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', forbidden_review)
    output = tmp_path / defect
    with pytest.raises(ValueError):
        run(ct, output, allow_upload=True)
    assert read_json(output / 'status.json')['status'] == 'failed'
    assert_no_export(output)


def test_configured_intensity_threshold_is_enforced_on_refinement(monkeypatch, tmp_path, refinement_case):
    ct, _, _ = refinement_case
    image = nib.load(ct)
    data = image.get_fdata().astype(np.float32)
    data[13, 39, 15] = -400
    nib.save(nib.Nifti1Image(data, image.affine, image.header), ct)
    def refine(case, selection, mask, api_config, progress_callback=None):
        mask[13, 39, 15] = 1
        return selection, mask, refinement_audit(1)
    def forbidden_review(*args):
        raise AssertionError('An above-threshold voxel must fail before final review.')
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', refine)
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', forbidden_review)
    output = tmp_path / 'configured_threshold'
    with pytest.raises(ValueError, match='working-air'):
        run(ct, output, threshold=-500, allow_upload=True)
    assert_no_export(output)


@pytest.mark.parametrize('phase, progress', [('boundary_refining', .72), ('slice_coordinating', .75)])
def test_refinement_api_failure_is_not_replaced_with_original_mask(monkeypatch, tmp_path, refinement_case, phase, progress):
    ct, fake_config, _ = refinement_case
    failure = RuntimeError('Refinement API echoed ' + fake_config.api_key)
    def fail(case, selection, mask, api_config, progress_callback=None):
        progress_callback(dict(phase=phase, progress=progress, message=fake_config.api_key))
        raise failure
    def forbidden_review(*args):
        raise AssertionError('API failure cannot continue to review/export.')
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', fail)
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', forbidden_review)
    output = tmp_path / phase
    with pytest.raises(RuntimeError) as caught:
        run(ct, output, allow_upload=True)
    assert caught.value is failure
    status = read_json(output / 'status.json')
    assert status['status'] == 'failed' and status['progress'] == progress
    for path in output.glob('*.json'):
        assert fake_config.api_key not in path.read_text(encoding='utf-8')
    assert_no_export(output)


def test_refinement_audit_is_redacted_before_reviewer_and_report(monkeypatch, tmp_path, refinement_case):
    ct, fake_config, _ = refinement_case
    def echo(case, selection, mask, api_config, progress_callback=None):
        audit = refinement_audit()
        audit['limitations'].append(fake_config.api_key)
        audit['boundary']['authorization'] = 'Bearer another-private-token'
        return selection, mask, audit
    def review(case, selection, mask, api_config):
        persisted = (case.options.output / 'refinement_audit.json').read_text(encoding='utf-8')
        assert fake_config.api_key not in persisted and 'another-private-token' not in persisted
        return passthrough_review(case, selection, mask, api_config)
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', echo)
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', review)
    output = tmp_path / 'redacted'
    report = run(ct, output, allow_upload=True)
    assert report['refinement_executed'] and not report['refinement_applied']
    assert '[REDACTED]' in json.dumps(report['refinement_workflow'])
    for path in output.glob('*.json'):
        text = path.read_text(encoding='utf-8')
        assert fake_config.api_key not in text and 'another-private-token' not in text


def test_manual_mode_skips_refinement_agents_and_marks_report(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError('Manual mode must not call refinement agents.')
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', forbidden)
    monkeypatch.setattr(config, 'load_api_config', forbidden)
    path = tmp_path / 'manual.json'
    path.write_text(json.dumps(dict(selections=[dict(side='left', candidate_id=1)])))
    output = tmp_path / 'manual'
    report = run(phantom(tmp_path), output, mode='manual', selection_file=path)
    assert not report['refinement_executed'] and not report['refinement_applied'] and report['refinement_workflow'] is None
    assert not (output / 'refinement_audit.json').exists()
