from datetime import datetime, timezone, timedelta
from hashlib import sha256

import pytest

from sinus_vlm import physician_memory as memory


def vote(root, case='case', context='general', choice='relaxed', **kwargs):
    return memory.record_choice('dr_test', case_sha256=sha256(case.encode()).hexdigest(),
        context=context, choice=choice, confirmation_sha256='a'*64, root=root, **kwargs)


def test_adaptation_requires_distinct_cases_not_repeated_same_case(tmp_path):
    for i in range(8):
        vote(tmp_path, event_id=f'vote_{i}')
    state = memory.snapshot('dr_test', root=tmp_path)
    assert state['contexts']['general']['unique_cases'] == 1
    assert state['style_bias'] == 0
    vote(tmp_path, case='case2'); vote(tmp_path, case='case3')
    state = memory.snapshot('dr_test', root=tmp_path)
    assert state['contexts']['general']['adaptive']
    assert 0 < state['style_bias'] <= .2
    assert state['contexts']['general']['preferred_option'] == 'relaxed'
    assert sum(state['contexts']['general']['preference_probabilities'].values()) == pytest.approx(1)


def test_context_doctor_current_patient_and_simulated_feedback_are_isolated(tmp_path):
    for i in range(3):
        vote(tmp_path, case=f'case{i}', context='ostium', choice='tight')
        vote(tmp_path, case=f'sim{i}', choice='relaxed', source='simulated_oracle')
    state = memory.snapshot('dr_test', root=tmp_path)
    assert state['contexts']['general']['unique_cases'] == 0
    assert state['style_bias'] == 0
    assert state['contexts']['ostium']['boundary_bias'] < 0
    state = memory.snapshot('dr_test', root=tmp_path, exclude_case=sha256(b'case1').hexdigest())
    assert not state['contexts']['ostium']['adaptive']
    assert memory.snapshot('another_doctor', root=tmp_path)['event_count'] == 0


def test_idempotency_reset_and_recency(tmp_path):
    event = vote(tmp_path, event_id='one_vote')
    assert vote(tmp_path, event_id='one_vote') == event
    with pytest.raises(ValueError, match='ID'):
        vote(tmp_path, event_id='one_vote', choice='tight')
    before = memory.fingerprint('dr_test', root=tmp_path)
    memory.reset_memory('dr_test', root=tmp_path)
    assert memory.fingerprint('dr_test', root=tmp_path) != before
    assert memory.snapshot('dr_test', root=tmp_path)['contexts']['general']['unique_cases'] == 0
    old = (datetime.now(timezone.utc) - timedelta(days=3650)).isoformat()
    for i in range(3):
        vote(tmp_path, case=f'old{i}', timestamp=old)
    state = memory.snapshot('dr_test', root=tmp_path)
    assert state['contexts']['general']['unique_cases'] == 3
    assert not state['contexts']['general']['adaptive']
    assert state['style_bias'] == 0


@pytest.mark.parametrize('value', ['../escape', 'D:/keys', 'con', 'COM1', 'lpt2', '', 'real name'])
def test_profile_id_is_a_safe_pseudonym(value):
    with pytest.raises(ValueError):
        memory.validate_doctor_id(value)
