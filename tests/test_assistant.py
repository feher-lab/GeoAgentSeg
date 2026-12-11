"""LangGraph case assistant: multi-agent instruction understanding, clinical report, Q&A."""
import json

import pytest

from sinus_vlm import physician_memory as memory, vlm
from sinus_vlm.assistant.graph import CaseContext, CaseGraph
from sinus_vlm.assistant.schemas import LocationSpec
from sinus_vlm.assistant.service import CaseAssistant, template_summary
from sinus_vlm.assistant.tools import candidate_range, geometry, patient_side
from sinus_vlm.conversation import read_turns
from sinus_vlm.doctor_iterations import current_revision
from test_conversation import cfg
from test_doctor_iterations import result


def fake_model(replies, calls):
    """Dispatch on the agent header (first prompt line); free-text agents get prose."""
    def request(config, prompt, images=(), **kw):
        header = prompt.split('\n', 1)[0]
        calls.append((header, [p.name for p in images], kw.get('free_text', False)))
        value = replies[header]
        value = value(prompt, images) if callable(value) else value
        return (value if isinstance(value, str) else json.dumps(value)), dict(response_id=header)
    return request


def case(tmp_path, monkeypatch):
    directory, ct = result(tmp_path)
    (tmp_path / 'job.json').write_text(json.dumps(dict(id='job1', status='completed', result_dir=str(directory))))
    (tmp_path / 'request.json').write_text(json.dumps(dict(ct=str(ct), intensity_offset=0)))
    monkeypatch.setattr(memory, 'MEMORY_ROOT', tmp_path / 'memory')
    assistant = CaseAssistant(cfg(tmp_path), job_dir=tmp_path, result_dir=directory, ct=str(ct), doctor_id='dr_test')
    return assistant, directory


REPLIES = {
    'INTENT ROUTER': dict(intent='adjust', language='en', reason='boundary change'),
    'LOCATION AGENT — where should the segmentation change?': dict(side='left', side_reference='patient',
        regions=['posterior'], quote='back of the left sinus'),
    'ACTION AGENT — what change does the physician want?': dict(operation='tighten', magnitude='slight',
        context='partial_volume', quote='pull in'),
    'GROUNDING AGENT — choose the exact slices to edit (vision).': dict(plane='coronal', start=8, end=11,
        confidence=.8, rationale='contour lies on the bright edge'),
    'VERIFIER AGENT — independent check before anything is previewed.': dict(consistent=True,
        message='I will tighten the posterior part of the patient left maxillary sinus (coronal 8–11).'),
}


def test_region_words_and_screen_side_map_to_slices():
    import numpy as np
    mask = np.zeros((20, 30, 15), np.uint8); mask[2:8, 3:27, 2:14] = 1
    geo = geometry(mask)
    anterior = candidate_range(LocationSpec(side='left', regions=['anterior']), 'left', geo, mask.shape)
    floor = candidate_range(LocationSpec(side='left', regions=['alveolar_recess']), 'left', geo, mask.shape)
    assert anterior['plane'] == 'coronal' and anterior['start'] > 15 and anterior['end'] == 26
    assert floor['plane'] == 'axial' and floor['start'] == 2 and floor['end'] < 7
    assert patient_side('left', 'screen') == 'right' and patient_side('left', 'patient') == 'left'


def test_adjust_runs_location_and_action_in_parallel_then_grounds_verifies_and_previews(tmp_path, monkeypatch):
    assistant, directory = case(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(vlm, '_request_model', fake_model(REPLIES, calls))
    reply = assistant.respond('Pull in the back of the left sinus a little')
    headers = [h for h, _, _ in calls]
    assert headers[0] == 'INTENT ROUTER' and set(headers[1:3]) == {
        'LOCATION AGENT — where should the segmentation change?', 'ACTION AGENT — what change does the physician want?'}
    assert headers[3].startswith('GROUNDING AGENT') and calls[3][1] == ['left_grounding_coronal.png']
    assert headers[4].startswith('VERIFIER AGENT') and reply['kind'] == 'proposal'
    turn = read_turns(directory, 'dr_test')[-1]
    assert turn['status'] == 'awaiting_confirmation' and turn['source'] == 'multi_agent_pipeline'
    assert (turn['proposal']['plane'], turn['proposal']['start'], turn['proposal']['end']) == ('coronal', 8, 11)
    assert turn['proposal']['option'] == 'tight' and [a['agent'] for a in turn['agents']][-2:] == ['grounding_agent', 'verifier_agent']
    assistant.respond('yes, apply it')
    assert current_revision(directory, 'dr_test')['current_revision_id'] != 'baseline'
    assistant.respond('undo')
    assert current_revision(directory, 'dr_test')['current_revision_id'] == 'baseline'
    kinds = [e['kind'] for e in assistant.history.entries() if e['role'] == 'assistant']
    assert kinds == ['proposal', 'text', 'text']


@pytest.mark.parametrize('location,action,expect', [
    (dict(side='unspecified', regions=['anterior']), dict(operation='tighten'), 'left or right'),
    (dict(side='both', regions=['whole']), dict(operation='expand'), 'Which side'),
    (dict(side='left', regions=['whole']), dict(operation='keep'), 'What should change'),
    (dict(side='right', regions=['whole']), dict(operation='tighten'), 'not part of the current segmentation')])
def test_ambiguity_is_asked_back_instead_of_guessed(tmp_path, monkeypatch, location, action, expect):
    assistant, directory = case(tmp_path, monkeypatch)
    replies = dict(REPLIES)
    replies['LOCATION AGENT — where should the segmentation change?'] = location
    replies['ACTION AGENT — what change does the physician want?'] = action
    calls = []
    monkeypatch.setattr(vlm, '_request_model', fake_model(replies, calls))
    reply = assistant.respond('change it')
    assert reply['kind'] == 'clarify' and expect in reply['content']
    assert not read_turns(directory, 'dr_test') and not any(h.startswith('GROUNDING') for h, _, _ in calls)


def test_verifier_can_stop_a_mismatched_command(tmp_path, monkeypatch):
    assistant, directory = case(tmp_path, monkeypatch)
    replies = dict(REPLIES)
    replies['VERIFIER AGENT — independent check before anything is previewed.'] = dict(
        consistent=False, question='You said “enlarge” but the command shrinks — which do you want?')
    monkeypatch.setattr(vlm, '_request_model', fake_model(replies, []))
    reply = assistant.respond('enlarge the back of the left sinus')
    assert reply['kind'] == 'clarify' and 'which do you want' in reply['content'] and not read_turns(directory, 'dr_test')


def test_grounding_outside_the_sinus_falls_back_to_the_region_rule(tmp_path, monkeypatch):
    assistant, directory = case(tmp_path, monkeypatch)
    replies = dict(REPLIES)
    replies['GROUNDING AGENT — choose the exact slices to edit (vision).'] = dict(plane='coronal', start=20, end=24)
    monkeypatch.setattr(vlm, '_request_model', fake_model(replies, []))
    assistant.respond('tighten the back of the left sinus')
    proposal = read_turns(directory, 'dr_test')[-1]['proposal']
    assert 8 <= proposal['start'] <= proposal['end'] <= 14


def test_clinical_summary_and_follow_up_question_are_natural_text(tmp_path, monkeypatch):
    assistant, directory = case(tmp_path, monkeypatch)
    calls = []
    replies = dict(REPLIES)
    replies['CLINICAL REPORTING AGENT'] = ('Findings. The left maxillary sinus air space was segmented and measures '
                                           'about 0.1 mL. Impression. Please review.')
    replies['INTENT ROUTER'] = dict(intent='question', language='en')
    replies['CLINICAL QUESTION AGENT'] = lambda prompt, images: ('The left sinus measures 0.1 mL.' if '"volumes_ml"' in prompt
                                                                 else 'missing facts')
    monkeypatch.setattr(vlm, '_request_model', fake_model(replies, calls))
    entry = assistant.clinical_summary()
    assert entry['kind'] == 'report' and entry['content'].startswith('Findings.')
    assert assistant.clinical_summary() is None                # posted once
    reply = assistant.respond('How big is the left sinus?')
    assert reply['content'] == 'The left sinus measures 0.1 mL.'
    assert [c[2] for c in calls if c[0] in ('CLINICAL REPORTING AGENT', 'CLINICAL QUESTION AGENT')] == [True, True]


def test_report_falls_back_to_clinical_template_when_the_model_fails(tmp_path, monkeypatch):
    assistant, directory = case(tmp_path, monkeypatch)
    def broken(*a, **k):
        raise RuntimeError('service down')
    monkeypatch.setattr(vlm, '_request_model', broken)
    entry = assistant.clinical_summary()
    assert '**Findings.**' in entry['content'] and 'aerated lumen' in entry['content']
    assert '所见' in template_summary(assistant.facts(), 'zh')


def test_screen_left_is_converted_to_patient_right_before_any_edit(tmp_path, monkeypatch):
    assistant, directory = case(tmp_path, monkeypatch)
    replies = dict(REPLIES)
    replies['LOCATION AGENT — where should the segmentation change?'] = dict(side='right', side_reference='screen',
                                                                              regions=['posterior'])
    monkeypatch.setattr(vlm, '_request_model', fake_model(replies, []))
    assistant.respond('the one on the right of the screen, back part, tighten')
    assert read_turns(directory, 'dr_test')[-1]['proposal']['side'] == 'left'


def test_tracing_to_external_services_is_disabled():
    import os
    import sinus_vlm.assistant  # noqa: F401
    assert os.environ['LANGSMITH_TRACING'] == 'false' and os.environ['LANGCHAIN_TRACING_V2'] == 'false'
