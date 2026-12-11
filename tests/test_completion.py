"""Completeness guarantee: an aerated sinus is never left without a mask."""
from types import SimpleNamespace

import numpy as np

from sinus_vlm import completion
from sinus_vlm.core import validate_selection
from sinus_vlm.lobes import plan_lobes


def volume(width=100):
    small = np.full((width, 40, 20), -1000.0, np.float32)
    small[10:90] = 40.0                       # head: x 10..89 mm -> midline 49.5 mm
    return SimpleNamespace(small=small, stride=np.array([1, 1, 1]), data=small,
                           canonical=SimpleNamespace(affine=np.eye(4)))


def cand(ident, x, ml, y=20.0, z=10.0):
    return dict(id=ident, volume_ml=ml, center_ras_mm=[x, y, z])


CANDS = [cand(1, 50, 30), cand(2, 25, 14), cand(3, 74, 15), cand(4, 40, 5, z=18), cand(5, 60, 4, z=18)]


def test_midline_is_the_centre_of_the_head():
    assert abs(completion.midline_x(volume()) - 49.5) <= 1.0


def test_missing_side_is_filled_with_the_mirror_candidate():
    chosen = [dict(side='right', candidate_id=3, confidence=.9, reason='model')]
    result, audit = completion.complete_selection(volume(), CANDS, chosen)
    assert [(s['side'], s['candidate_id']) for s in result] == [('left', 2), ('right', 3)]
    assert result[0]['source'] == 'anatomical_completion' and result[0]['confidence'] is None
    assert result[1] == chosen[0]                      # the model's own choice is untouched
    assert audit['filled'][0]['side'] == 'left' and audit['filled'][0]['mirror_distance_mm'] <= 2
    assert validate_selection({'selections': result}, CANDS)[0]['source'] == 'anatomical_completion'


def test_empty_identifier_answer_gets_the_best_pair_not_the_nasal_airway():
    result, audit = completion.complete_selection(volume(), CANDS, [])
    assert [(s['side'], s['candidate_id']) for s in result] == [('left', 2), ('right', 3)]
    assert not audit['unresolved']


def test_side_without_any_lateral_air_stays_empty_and_is_reported():
    only_right = [c for c in CANDS if c['id'] != 2]
    result, audit = completion.complete_selection(volume(), only_right, [])
    assert [(s['side'], s['candidate_id']) for s in result] == [('right', 3)]
    assert audit['unresolved'] == [dict(side='left', reason='no_candidate_passes_the_anatomical_gates')]


def test_choice_on_the_wrong_side_of_the_midline_is_repaired():
    swapped = [dict(side='left', candidate_id=3, confidence=.9, reason=''), dict(side='right', candidate_id=2, confidence=.9, reason='')]
    result, audit = completion.complete_selection(volume(), CANDS, swapped)
    assert [(s['side'], s['candidate_id']) for s in result] == [('left', 2), ('right', 3)]
    assert len(audit['repaired']) == 2


def test_complete_and_consistent_selection_is_returned_unchanged():
    chosen = [dict(side='left', candidate_id=2, confidence=.9, reason='a'), dict(side='right', candidate_id=3, confidence=.8, reason='b')]
    result, audit = completion.complete_selection(volume(), CANDS, chosen)
    assert result == chosen and not audit['filled'] and not audit['repaired']


def test_selection_keeps_the_leak_note_from_the_identifier():
    payload = {'selections': [dict(side='left', candidate_id=2, confidence=.7, reason='r', extends_into=['middle meatus'])]}
    assert validate_selection(payload, CANDS)[0]['extends_into'] == ['middle meatus']


def test_identifier_prompt_requires_selecting_a_partly_contaminated_candidate():
    from sinus_vlm.vlm import PROMPT, SELECTION_SCHEMA
    assert 'STILL SELECT IT' in PROMPT and 'must not be selected' not in PROMPT
    assert 'extends_into' in SELECTION_SCHEMA['properties']['selections']['items']['properties']


def test_medial_ambiguous_lobe_defaults_to_drop_only_on_a_suspect_side():
    spacing = np.array([1.0, 1.0, 1.0])
    data = np.zeros((70, 40, 40), np.uint8)
    xx, yy, zz = np.ogrid[:70, :40, :40]
    data[(xx - 20) ** 2 + (yy - 20) ** 2 + (zz - 20) ** 2 <= 14 ** 2] = 1      # main lobe (patient left, low x)
    data[(xx - 47) ** 2 + (yy - 20) ** 2 + (zz - 20) ** 2 <= 9 ** 2] = 1       # deep lobe towards the midline
    data[30:40, 19:22, 19:22] = 1                                              # narrow neck
    vol = SimpleNamespace(spacing=spacing, canonical=SimpleNamespace(affine=np.eye(4)))
    plain = plan_lobes(vol, data)['left'].lobes
    suspect = plan_lobes(vol, data, ('left',))['left'].lobes
    assert plain and plain[0]['category'] == 'ambiguous' and plain[0]['default_action'] == 'keep'
    assert 'medial' in suspect[0]['position'] and suspect[0]['default_action'] == 'drop'
