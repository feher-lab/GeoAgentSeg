"""The final export gate must fail closed when independent review rejects a mask."""
import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from sinus_vlm import config, engine, refinement_agents, sinus_agents, vlm
from sinus_vlm.domain import CaseSelection
from sinus_vlm.pipeline import run
from test_pipeline import phantom


@pytest.fixture
def identified_case(monkeypatch, tmp_path):
    fake_config = SimpleNamespace(api_key='fake-secret-for-agent-pipeline')
    monkeypatch.setattr(config, 'load_api_config', lambda path=None: fake_config)
    def identify(candidates, images, api_config, **kwargs):
        return [dict(side='left' if item['center_voxel'][0] < 32 else 'right',
                     candidate_id=item['id']) for item in candidates], {'model': 'fake-identifier'}
    def forbid_network(*args, **kwargs):
        raise AssertionError('Pipeline integration tests cannot contact external APIs.')
    monkeypatch.setattr(vlm, 'select_with_vlm', identify)
    monkeypatch.setattr(vlm, 'post_json', forbid_network)
    def passthrough_refinement(case, selection, mask, api_config, progress_callback=None):
        if progress_callback:
            progress_callback(dict(phase='slice_coordinating', progress=.75, message='Synthetic progress'))
        return selection, mask, dict(workflow='mocked_refinement_for_review_gate_test',
                                    change_statistics={}, coverage={}, limitations=[])
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', passthrough_refinement)
    return phantom(tmp_path), fake_config


def audit_for(selection, accepted_sides):
    return dict(workflow='maxillary_only_identifier_and_mask_reviewer',
        target='maxillary_air_space', accepted_sides=list(accepted_sides),
        rejected_sides=[item['side'] for item in selection.selections if item['side'] not in accepted_sides],
        decisions=[dict(side=item['side'], candidate_id=item['candidate_id'],
                        accepted=item['side'] in accepted_sides, reason='Synthetic review verdict')
                   for item in selection.selections],
        reviewer_provenance={'model': 'fake-reviewer'}, limitations=['Synthetic test'],
        review_sampling_mm=2.0)


def reviewer_for(accepted_sides, return_unfiltered=False):
    def review(case, selection, mask, api_config):
        assert not (case.options.output / 'maxillary_mask.nii.gz').exists()
        assert not (case.options.output / 'model_3d.html').exists()
        accepted = [item for item in selection.selections if item['side'] in accepted_sides]
        audit = audit_for(selection, accepted_sides)
        labels = [1 if side == 'left' else 2 for side in accepted_sides]
        approved_mask = mask if return_unfiltered else np.where(np.isin(mask, labels), mask, 0).astype(np.uint8)
        return CaseSelection(accepted, dict(selection.provenance, agent_workflow=audit)), approved_mask, audit
    return review


def assert_no_final_artifacts(output):
    for name in ('maxillary_mask.nii.gz', 'overlay.png', 'model_3d.html', 'report.json',
                 'left_maxillary.stl', 'right_maxillary.stl'):
        assert not (output / name).exists(), name


def test_all_rejected_abstains_and_persists_empty_final_selection(monkeypatch, tmp_path, identified_case):
    ct, _ = identified_case
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', reviewer_for([]))
    output = tmp_path / 'rejected'
    phases = []
    with pytest.raises(ValueError, match='rejected all'):
        run(ct, output, allow_upload=True, progress_callback=lambda item: phases.append(item['phase']))
    assert phases[-2:] == ['reviewing', 'abstained']
    assert json.loads((output / 'status.json').read_text(encoding='utf-8'))['status'] == 'abstained'
    assert json.loads((output / 'selection.json').read_text(encoding='utf-8'))['selections'] == []
    audit = json.loads((output / 'agent_audit.json').read_text(encoding='utf-8'))
    assert audit['accepted_sides'] == [] and set(audit['rejected_sides']) == {'left', 'right'}
    assert_no_final_artifacts(output)


def test_partial_approval_exports_only_accepted_side_even_if_adapter_returns_both(monkeypatch, tmp_path, identified_case):
    ct, _ = identified_case
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', reviewer_for(['right'], return_unfiltered=True))
    output = tmp_path / 'partial'
    report = run(ct, output, allow_upload=True)
    mask = np.asarray(nib.load(output / 'maxillary_mask.nii.gz').dataobj)
    assert set(np.unique(mask)) == {0, 2}
    assert report['agent_reviewed'] and report['maxillary_only']
    assert report['agent_review']['accepted_sides'] == ['right']
    assert report['agent_review']['rejected_sides'] == ['left']
    assert report['missing_sides'] == ['left'] and report['volumes_ml']['left'] == 0
    assert [item['side'] for item in report['selections']] == ['right']
    assert (output / 'right_maxillary.stl').exists() and not (output / 'left_maxillary.stl').exists()


def test_review_api_failure_never_exports_identifier_mask_or_secret(monkeypatch, tmp_path, identified_case):
    ct, fake_config = identified_case
    failure = RuntimeError('review server echoed ' + fake_config.api_key)
    def fail(*args):
        raise failure
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', fail)
    output = tmp_path / 'review_error'
    with pytest.raises(RuntimeError) as caught:
        run(ct, output, allow_upload=True)
    assert caught.value is failure
    status = json.loads((output / 'status.json').read_text(encoding='utf-8'))
    assert status['status'] == 'failed' and status['progress'] == .79
    for path in output.glob('*.json'):
        assert fake_config.api_key not in path.read_text(encoding='utf-8')
    assert_no_final_artifacts(output)


def test_reviewed_audit_and_report_are_redacted_and_remain_unreviewed_research(monkeypatch, tmp_path, identified_case):
    ct, fake_config = identified_case
    def echo(case, selection, mask, api_config):
        approved, reviewed, audit = reviewer_for(['left', 'right'])(case, selection, mask, api_config)
        audit['limitations'].append(fake_config.api_key)
        audit['reviewer_provenance']['authorization'] = 'Bearer another-private-token'
        return approved, reviewed, audit
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', echo)
    output = tmp_path / 'audit'
    report = run(ct, output, allow_upload=True)
    assert report['status'] == 'unreviewed'
    assert report['agent_reviewed'] and report['agent_review']['reviewer']['model'] == 'fake-reviewer'
    assert any('does not establish medical correctness' in warning for warning in report['warnings'])
    for path in output.glob('*.json'):
        text = path.read_text(encoding='utf-8')
        assert fake_config.api_key not in text and 'another-private-token' not in text
    assert '[REDACTED]' in (output / 'agent_audit.json').read_text(encoding='utf-8')


def test_manual_mode_skips_identifier_and_reviewer_and_marks_report(monkeypatch, tmp_path):
    def forbid(*args, **kwargs):
        raise AssertionError('Manual mode cannot call an agent or load its credentials.')
    monkeypatch.setattr(config, 'load_api_config', forbid)
    monkeypatch.setattr(sinus_agents, 'identify_maxillary_sinuses', forbid)
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', forbid)
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', forbid)
    selection = tmp_path / 'manual.json'
    selection.write_text(json.dumps(dict(selections=[dict(side='left', candidate_id=1)])))
    output = tmp_path / 'manual'
    phases = []
    report = run(phantom(tmp_path), output, mode='manual', selection_file=selection,
                 progress_callback=lambda item: phases.append(item['phase']))
    assert not report['agent_reviewed'] and report['agent_review'] is None
    assert not report['refinement_executed'] and not report['refinement_applied'] and report['refinement_workflow'] is None
    assert report['maxillary_only'] and 'reviewing' not in phases
    assert not (output / 'agent_audit.json').exists()
    assert any('not undergone independent agent review' in warning for warning in report['warnings'])


@pytest.mark.parametrize('defect', ['add_voxel', 'relabel', 'bad_shape', 'bad_label', 'new_candidate'])
def test_review_cannot_add_or_relabel_voxels_or_switch_selected_candidates(monkeypatch, tmp_path, identified_case, defect):
    ct, _ = identified_case
    def corrupt(case, selection, mask, api_config):
        reviewed = mask.copy()
        approved = [dict(item) for item in selection.selections]
        if defect == 'add_voxel':
            reviewed[0, 0, 0] = 1
        elif defect == 'relabel':
            reviewed[reviewed == 1] = 2
        elif defect == 'bad_shape':
            reviewed = reviewed[:-1]
        elif defect == 'bad_label':
            reviewed[0, 0, 0] = 99
        elif defect == 'new_candidate':
            approved[0]['candidate_id'] = 9999
        return CaseSelection(approved, selection.provenance), reviewed, audit_for(selection, ['left', 'right'])
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', corrupt)
    output = tmp_path / defect
    with pytest.raises(ValueError):
        run(ct, output, allow_upload=True)
    assert json.loads((output / 'status.json').read_text(encoding='utf-8'))['status'] == 'failed'
    assert_no_final_artifacts(output)
