"""Application-service tests use synthetic CT and stubbed commercial adapters."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from sinus_vlm import config, engine, vlm
from sinus_vlm.domain import RunOptions
from sinus_vlm.domain import CaseSelection
from sinus_vlm.pipeline import run
from test_pipeline import phantom


@pytest.fixture
def api_stub(monkeypatch):
    fake = SimpleNamespace(api_key='synthetic-secret-used-only-in-tests')
    monkeypatch.setattr(config, 'load_api_config', lambda path=None: fake)
    def forbid_network(*args, **kwargs):
        raise AssertionError('Service tests must never contact external APIs.')
    monkeypatch.setattr(vlm, 'post_json', forbid_network)
    return fake


def select_both(candidates, images, api_config, **kwargs):
    return [dict(side='left' if c['center_voxel'][0] < 32 else 'right',
                 candidate_id=c['id']) for c in candidates], dict(model='fake-vision')


def allow_review(monkeypatch):
    """These original service tests isolate phases; review has its own test file."""
    from sinus_vlm import refinement_agents, sinus_agents
    def refine(case, selection, mask, api_config, progress_callback=None):
        if progress_callback:
            progress_callback(dict(phase='slice_coordinating', progress=.75, message='Synthetic progress'))
        return selection, mask, dict(workflow='mocked_refinement_for_service_test',
                                    change_statistics={}, coverage={}, limitations=[])
    def approve(case, selection, mask, api_config):
        audit = dict(workflow='mocked_review_for_service_test',
                     accepted_sides=[item['side'] for item in selection.selections],
                     rejected_sides=[], reviewer_provenance={})
        return CaseSelection(selection.selections, selection.provenance), mask, audit
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', approve)
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', refine)


def read_status(output):
    return json.loads((output / 'status.json').read_text(encoding='utf-8'))


def test_success_phases_are_durable_and_native_mask_is_preserved(monkeypatch, tmp_path, api_stub):
    allow_review(monkeypatch)
    monkeypatch.setattr(vlm, 'select_with_vlm', select_both)
    ct = phantom(tmp_path)
    output = tmp_path / 'run'
    snapshots = []
    def observe(snapshot):
        assert read_status(output) == snapshot
        snapshots.append(snapshot)
    report = run(ct, output, allow_upload=True, progress_callback=observe)
    assert [s['phase'] for s in snapshots] == [
        'queued', 'loading', 'proposing', 'locating', 'segmenting', 'lobe_pruning', 'ostium_gate', 'boundary_refining',
        'slice_coordinating', 'reviewing', 'exporting', 'completed']
    values = [s['progress'] for s in snapshots]
    assert values == sorted(values) and values[0] == 0 and values[-1] == 1
    assert all(s['phase'] == s['status'] and 0 <= s['progress'] <= 1 for s in snapshots)
    assert read_status(output)['status'] == 'completed'
    assert report['status'] == 'unreviewed'
    assert report['input_sha256'] == hashlib.sha256(ct.read_bytes()).hexdigest()
    mask = nib.load(output / 'maxillary_mask.nii.gz')
    original = nib.load(ct)
    assert mask.shape == original.shape and np.allclose(mask.affine, original.affine)
    assert set(np.unique(np.asarray(mask.dataobj))) == {0, 1, 2}
    for name in ('report.json', 'selection.json', 'overlay.png', 'model_3d.html'):
        assert (output / name).exists()


def test_abstention_remains_terminal_for_batch_accounting(monkeypatch, tmp_path, api_stub):
    monkeypatch.setattr(vlm, 'select_with_vlm', lambda *args, **kwargs: ([], {}))
    # No side from the identifier AND none from the anatomical prior -> terminal abstention.
    from sinus_vlm import completion
    monkeypatch.setattr(completion, 'complete_selection', lambda volume, candidates, selections: (
        [], dict(filled=[], repaired=[], unresolved=[dict(side='left'), dict(side='right')])))
    output = tmp_path / 'abstain'
    snapshots = []
    with pytest.raises(ValueError, match='No candidate selected'):
        run(phantom(tmp_path), output, allow_upload=True, progress_callback=snapshots.append)
    assert read_status(output)['status'] == 'abstained'
    assert snapshots[-1]['phase'] == 'abstained'
    assert not (output / 'maxillary_mask.nii.gz').exists()
    assert not (output / 'report.json').exists()


def test_api_failure_is_propagated_without_fallback_or_error_text_persistence(monkeypatch, tmp_path, api_stub):
    failure = RuntimeError('service echoed ' + api_stub.api_key)
    def fail(*args, **kwargs):
        raise failure
    def forbidden_segment(*args, **kwargs):
        raise AssertionError('API failure must not trigger local segmentation.')
    monkeypatch.setattr(vlm, 'select_with_vlm', fail)
    monkeypatch.setattr(engine, 'segment', forbidden_segment)
    output = tmp_path / 'failed'
    with pytest.raises(RuntimeError) as caught:
        run(phantom(tmp_path), output, allow_upload=True)
    assert caught.value is failure
    assert read_status(output)['status'] == 'failed'
    assert read_status(output)['progress'] == .45
    for path in output.glob('*.json'):
        assert api_stub.api_key not in path.read_text(encoding='utf-8')
    assert not (output / 'maxillary_mask.nii.gz').exists()


def test_loading_failure_has_safe_persisted_status(tmp_path):
    output = tmp_path / 'missing_ct'
    with pytest.raises(FileNotFoundError):
        run(tmp_path / 'does-not-exist.nii', output, mode='prepare')
    status = read_status(output)
    assert status['status'] == 'failed' and status['progress'] == .05
    assert 'does-not-exist' not in status['message']


def test_prepare_only_creates_portable_bundle_without_api_or_mask(monkeypatch, tmp_path):
    def forbid(*args, **kwargs):
        raise AssertionError('Prepare mode must not load commercial credentials or select anatomy.')
    monkeypatch.setattr(config, 'load_api_config', forbid)
    monkeypatch.setattr(vlm, 'select_with_vlm', forbid)
    output = tmp_path / 'prepared'
    result = run(phantom(tmp_path), output, mode='prepare')
    request = json.loads((output / 'vlm_request.json').read_text(encoding='utf-8'))
    assert result['mode'] == 'prepare' and result['candidate_count'] == 2
    assert request['images'] and all(not Path(p).is_absolute() for p in request['images'])
    assert (output / 'selection_template.json').exists()
    assert not (output / 'maxillary_mask.nii.gz').exists()
    assert read_status(output)['status'] == 'completed'


def test_manual_selection_preserves_service_contract_without_api(monkeypatch, tmp_path):
    def forbid(*args, **kwargs):
        raise AssertionError('Manual mode must not load commercial credentials.')
    monkeypatch.setattr(config, 'load_api_config', forbid)
    ct = phantom(tmp_path)
    selection_path = tmp_path / 'reviewed.json'
    selection_path.write_text(json.dumps(dict(selections=[dict(side='left', candidate_id=1)])))
    output = tmp_path / 'manual'
    report = run(ct, output, mode='manual', selection_file=selection_path)
    assert not report['vlm_called'] and report['api'] is None
    assert report['missing_sides'] == ['right']
    assert read_status(output)['status'] == 'completed'


def test_model_echoed_credentials_are_redacted_before_persistence(monkeypatch, tmp_path, api_stub):
    allow_review(monkeypatch)
    def echo(candidates, images, api_config, **kwargs):
        selected, provenance = select_both(candidates, images, api_config)
        selected[0]['reason'] = 'echoed: ' + api_stub.api_key
        provenance['usage'] = {'echoed': api_stub.api_key}
        provenance['raw_response'] = {'authorization': 'Bearer another-secret'}
        return selected, provenance
    monkeypatch.setattr(vlm, 'select_with_vlm', echo)
    output = tmp_path / 'redacted'
    report = run(phantom(tmp_path), output, allow_upload=True)
    assert api_stub.api_key not in json.dumps(report)
    for path in output.glob('*.json'):
        text = path.read_text(encoding='utf-8')
        assert api_stub.api_key not in text and 'another-secret' not in text
    assert '[REDACTED]' in (output / 'selection.json').read_text(encoding='utf-8')


def test_progress_observer_failure_does_not_interrupt_artifact_creation(monkeypatch, tmp_path, api_stub):
    allow_review(monkeypatch)
    monkeypatch.setattr(vlm, 'select_with_vlm', select_both)
    def broken_observer(snapshot):
        raise RuntimeError('UI observer has disconnected')
    output = tmp_path / 'observer'
    report = run(phantom(tmp_path), output, allow_upload=True, progress_callback=broken_observer)
    assert report['selections'] and read_status(output)['status'] == 'completed'


@pytest.mark.parametrize('overrides', [
    {'mode': 'local'}, {'threshold': float('nan')}, {'threshold': -1000},
    {'opening_mm': float('inf')}, {'opening_mm': 4}, {'intensity_offset': float('nan')},
    {'threshold': True}, {'mode': 'manual'},
])
def test_invalid_inputs_fail_without_creating_outputs(tmp_path, overrides):
    output = tmp_path / 'invalid'
    with pytest.raises(ValueError):
        RunOptions(tmp_path / 'ct.nii', output, allow_upload=True, **overrides)
    assert not output.exists()


def test_existing_output_is_not_overwritten(tmp_path):
    output = tmp_path / 'existing'
    output.mkdir()
    marker = output / 'status.json'
    marker.write_text('{"status":"prior-run"}', encoding='utf-8')
    with pytest.raises(ValueError, match='not empty'):
        run(tmp_path / 'ct.nii', output, mode='prepare')
    assert json.loads(marker.read_text())['status'] == 'prior-run'


def test_side_left_out_by_the_identifier_is_still_segmented(monkeypatch, tmp_path, api_stub):
    """The P004 situation: the model selects one side only; the result must still be bilateral."""
    allow_review(monkeypatch)
    def right_only(candidates, images, api_config, **kwargs):
        both, meta = select_both(candidates, images, api_config)
        return [s for s in both if s['side'] == 'right'], meta
    monkeypatch.setattr(vlm, 'select_with_vlm', right_only)
    output = tmp_path / 'one_side'
    report = run(phantom(tmp_path), output, allow_upload=True)
    assert report['missing_sides'] == [] and all(report['volumes_ml'][side] > 0 for side in ('left', 'right'))
    assert [f['side'] for f in report['completion']['filled']] == ['left']
    left = next(s for s in report['selections'] if s['side'] == 'left')
    assert left['source'] == 'anatomical_completion'
    assert any('anatomical prior' in w for w in report['warnings'])
    assert set(np.unique(np.asanyarray(nib.load(str(output / 'maxillary_mask.nii.gz')).dataobj))) == {0, 1, 2}


def _count_refinements(monkeypatch, flag=None):
    """Mock boundary agents (counted) and reviewer (optionally flagging one side)."""
    from sinus_vlm import engine, refinement_agents, sinus_agents
    calls = []
    def refine(case, selection, mask, api_config, progress_callback=None):
        calls.append([s['side'] for s in selection.selections])
        return selection, mask, dict(workflow='mock', change_statistics={}, coverage={}, limitations=[])
    def review(case, selection, mask, api_config):
        audit = dict(workflow='mock', accepted_sides=[s['side'] for s in selection.selections], rejected_sides=[],
                     flagged_sides=[dict(side=flag, contamination=['ethmoid'], reason='r')] if flag else [], reviewer_provenance={})
        return CaseSelection(selection.selections, selection.provenance), mask, audit
    monkeypatch.setattr(refinement_agents, 'refine_maxillary_mask', refine)
    monkeypatch.setattr(sinus_agents, 'review_maxillary_mask', review)
    monkeypatch.setattr(engine, 'REFINEMENT_POLICY', 'on_demand')
    return calls


def test_boundary_agents_are_skipped_when_no_stage_reports_doubt(monkeypatch, tmp_path, api_stub):
    calls = _count_refinements(monkeypatch)
    monkeypatch.setattr(vlm, 'select_with_vlm', select_both)
    output = tmp_path / 'fast'
    report = run(phantom(tmp_path), output, allow_upload=True)
    assert calls == [] and report['missing_sides'] == []
    skipped = json.loads((output / 'refinement_audit.json').read_text())
    assert skipped['skipped'] and skipped['policy'] == 'on_demand'
    phases = [json.loads(line)['data'].get('phase') for line in (output / 'logs' / 'events.jsonl').read_text().splitlines()
              if json.loads(line)['event'] == 'progress']
    assert 'boundary_refining' not in phases and 'ostium_gate' in phases and 'reviewing' in phases
    assert (output / 'agent_refinement' / 'ostium_gate' / 'gated_mask.nii.gz').exists()


def test_boundary_agents_run_when_the_reviewer_flags_a_side_or_a_side_was_filled(monkeypatch, tmp_path, api_stub):
    calls = _count_refinements(monkeypatch, flag='right')
    monkeypatch.setattr(vlm, 'select_with_vlm', select_both)
    report = run(phantom(tmp_path), tmp_path / 'flagged', allow_upload=True)
    assert len(calls) == 1 and report['refinement_workflow'] is not None            # late escalation, once
    calls = _count_refinements(monkeypatch)
    def right_only(candidates, images, api_config, **kwargs):
        both, meta = select_both(candidates, images, api_config)
        return [s for s in both if s['side'] == 'right'], meta
    monkeypatch.setattr(vlm, 'select_with_vlm', right_only)
    run(phantom(tmp_path), tmp_path / 'filled', allow_upload=True)
    assert len(calls) == 1                                                           # early: a side came from the prior


def test_identifier_choice_against_the_position_prior_gets_one_second_look(monkeypatch, tmp_path, api_stub):
    """The benchmark failure: a wrong cavity named with high confidence on both sides."""
    calls = _count_refinements(monkeypatch)
    looks = []
    def swapped_then_right(candidates, images, api_config, **kwargs):
        looks.append((len(candidates), kwargs.get('user_instruction', '')[:11], len(kwargs.get('supplementary_image_paths') or [])))
        both, meta = select_both(candidates, images, api_config)
        if len(looks) == 1:                                    # first reading: left and right exchanged
            both = [dict(s, side='right' if s['side'] == 'left' else 'left') for s in both]
        return both, meta
    monkeypatch.setattr(vlm, 'select_with_vlm', swapped_then_right)
    output = tmp_path / 'second'
    report = run(phantom(tmp_path), output, allow_upload=True)
    assert len(looks) == 2 and looks[1][1] == 'SECOND LOOK' and looks[1][2] >= 1    # one extra, with other planes
    sides = {s['side']: s for s in report['selections']}
    assert sides['left']['second_look'] == 'changed' and sides['right']['second_look'] == 'changed'
    assert any('second look' in w for w in report['warnings']) and report['missing_sides'] == []
    assert calls == []                                          # resolved: no need to escalate
    assert (output / 'candidate_views' / 'second_look').is_dir()


def test_an_unusable_identifier_answer_falls_back_to_the_anatomical_prior(monkeypatch, tmp_path, api_stub):
    """Seen with DeepSeek (P037): 'Unknown, non-integer or duplicate candidate ID' used to fail the case."""
    _count_refinements(monkeypatch)
    def broken(candidates, images, api_config, **kwargs):
        raise ValueError('Unknown, non-integer or duplicate candidate ID.')
    monkeypatch.setattr(vlm, 'select_with_vlm', broken)
    report = run(phantom(tmp_path), tmp_path / 'fallback', allow_upload=True)
    assert report['missing_sides'] == [] and all(report['volumes_ml'][s] > 0 for s in ('left', 'right'))
    assert {s['source'] for s in report['selections']} == {'anatomical_completion'}
    assert any('no usable answer' in w for w in report['warnings'])
