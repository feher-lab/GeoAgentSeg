"""Sinus / nasal-cavity boundary: geometric gate, agent parsing, arbiter and workflow."""
import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from sinus_vlm import ostium_agents as agents
from sinus_vlm import ostium_gate as gate
from sinus_vlm.ostium_gate import KEEP


def phantom():
    """Left sinus (sphere) with: a thin channel into a big 'nasal' space, and a thin blind recess."""
    data = np.full((90, 70, 70), 60.0, np.float32)
    xx, yy, zz = np.ogrid[:90, :70, :70]
    sinus = (xx - 28) ** 2 + (yy - 35) ** 2 + (zz - 35) ** 2 <= 15 ** 2
    channel = (xx >= 40) & (xx <= 60) & ((yy - 35) ** 2 + (zz - 42) ** 2 <= 1.2 ** 2)      # ~3 mm wide ostium
    nasal = (xx >= 60) & (xx <= 80) & (np.abs(yy - 35) <= 14) & (np.abs(zz - 35) <= 22)
    recess = (zz >= 8) & (zz <= 22) & ((xx - 28) ** 2 + (yy - 35) ** 2 <= 1.2 ** 2)        # blind, enclosed by bone
    data[sinus | channel | nasal | recess] = -1000
    mask = np.zeros(data.shape, np.uint8)
    mask[sinus | recess | (channel & (xx <= 56))] = 1                                        # mask leaks 16 mm into the channel
    volume = SimpleNamespace(data=data, spacing=np.ones(3), canonical=SimpleNamespace(affine=np.eye(4)))
    return volume, mask, dict(sinus=sinus, channel=channel, recess=recess)


def test_only_the_channel_towards_outside_air_is_a_site_and_the_blind_recess_is_not():
    volume, mask, parts = phantom()
    plan = gate.plan_gates(volume, mask)['left']
    assert len(plan.rows) == 1
    site = plan.sites == plan.rows[0]['site_id']
    box_recess = parts['recess'][plan.box] & plan.mask_region
    assert not np.any(site & box_recess)                       # the recess is never offered for cutting
    assert plan.rows[0]['air_beyond_ml'] > 1 and plan.rows[0]['length_mm'] >= 8
    levels = plan.rows[0]['removed_ml_by_level']
    assert all(levels[str(a)] <= levels[str(b)] for a, b in zip(gate.LEVELS_MM, gate.LEVELS_MM[1:]))   # nested cuts


def test_default_cut_removes_the_channel_and_keeps_body_and_recess():
    volume, mask, parts = phantom()
    plans = gate.plan_gates(volume, mask)
    gated, audit = gate.apply_gates(mask, plans)
    channel_in_mask = parts['channel'] & (mask == 1) & ~parts['sinus']
    assert (gated[channel_in_mask] == 0).mean() > 0.85         # the leak into the channel is gone
    assert (gated[parts['recess'] & ~parts['sinus']] == 1).mean() > 0.95
    assert (gated[parts['sinus']] == 1).mean() > 0.98
    assert not np.any((gated != 0) & (mask == 0)) and audit['left']['sites'][0]['decided_by'] == 'tool_default'


def test_keep_choice_changes_nothing_and_bad_choices_are_rejected():
    volume, mask, _ = phantom()
    plans = gate.plan_gates(volume, mask)
    site = plans['left'].rows[0]['site_id']
    kept, audit = gate.apply_gates(mask, plans, {('left', site): KEEP})
    assert np.array_equal(kept, mask) and audit['left']['sites'][0]['decided_by'] == 'agents'
    with pytest.raises(ValueError, match='unknown site'):
        gate.apply_gates(mask, plans, {('left', 99): 2.0})
    with pytest.raises(ValueError, match='prepared levels'):
        gate.apply_gates(mask, plans, {('left', site): 1.7})


def test_budget_falls_back_to_a_cut_farther_out(monkeypatch):
    volume, mask, _ = phantom()
    plans = gate.plan_gates(volume, mask)
    monkeypatch.setattr(gate, 'MAX_REMOVED_FRACTION', 1e-6)
    gated, audit = gate.apply_gates(mask, plans)
    assert np.array_equal(gated, mask) and audit['left']['sites'][0]['decided_by'] == 'budget_limit'


def answer(cut='D', structure='ostium_infundibulum', confidence=.9, wall=True):
    return dict(structure=structure, medial_wall_visible=wall, wall_band=None if cut == 'keep' else cut,
                cut=cut, confidence=confidence, reason='r')


def test_arbiter_rules():
    C = agents.DEFAULT_INDEX
    assert agents.arbitrate(None, None) == (C, 'default_no_critic')
    assert agents.arbitrate(answer('E'), None)[0] == C + 1                       # unreviewed: one step only
    assert agents.arbitrate(answer('A'), None)[0] == C - 1
    assert agents.arbitrate(answer('E'), dict(best=2, adjust='none', reason=''))[0] == agents.cut_index('E')
    assert agents.arbitrate(answer('E'), dict(best=1, adjust='none', reason=''))[0] == C
    assert agents.arbitrate(answer('C'), dict(best=1, adjust='toward_sinus', reason=''))[0] == C + 1
    assert agents.arbitrate(answer('C'), dict(best=1, adjust='toward_nose', reason=''))[0] == C - 1
    assert agents.arbitrate(answer('E', confidence=.3), dict(best=1, adjust='none', reason=''))[0] == C   # low confidence ignored
    # "keep" is honoured only for a recess / rim, never for a passage into the nose
    assert agents.locator_index(answer('keep')) == C
    assert agents.locator_index(answer('keep', structure='sinus_recess')) == 0
    assert agents.arbitrate(answer('keep', structure='sinus_recess'), dict(best=1, adjust='none', reason=''))[0] == 0
    # the critic cannot push a passage down to "keep"
    assert agents.arbitrate(answer('A'), dict(best=1, adjust='toward_nose', reason=''))[0] == 1
    assert agents.arbitrate(answer('E'), dict(best=2, adjust='toward_sinus', reason=''))[0] == len(agents.SCALE) - 1


def test_parsers_reject_unlisted_sites_and_bad_fields():
    allowed = {('left', 1)}
    good = dict(sites=[dict(side='left', site_id=1, **answer())], limitations='')
    assert agents.parse_locator(json.dumps(good), allowed)[('left', 1)]['cut'] == 'D'
    for change in (dict(site_id=2), dict(cut='F'), dict(structure='nose'), dict(confidence=2), dict(medial_wall_visible='yes')):
        bad = dict(sites=[dict(good['sites'][0], **change)], limitations='')
        with pytest.raises(ValueError):
            agents.parse_locator(bad, allowed)
    verdict = dict(sites=[dict(side='left', site_id=1, best=1, adjust='none', reason='')], limitations='')
    assert agents.parse_critic(verdict, allowed)[('left', 1)]['best'] == 1
    for change in (dict(best=3), dict(adjust='left'), dict(side='right')):
        with pytest.raises(ValueError):
            agents.parse_critic(dict(sites=[dict(verdict['sites'][0], **change)], limitations=''), allowed)


def make_case(tmp_path):
    volume, mask, parts = phantom()
    image = nib.Nifti1Image(volume.data, np.eye(4))
    volume.original = image; volume.canonical = image
    case = SimpleNamespace(volume=volume, options=SimpleNamespace(output=tmp_path, threshold=-300))
    return case, mask, parts


def test_workflow_without_a_model_applies_the_default_and_writes_an_audit(tmp_path):
    case, mask, _ = make_case(tmp_path)
    gated, audit = agents.gate_ostia(case, None, mask, None)
    assert gated.sum() < mask.sum() and not audit['api_called'] and audit['decisions'] == []
    folder = tmp_path / 'agent_refinement' / 'ostium_gate'
    assert (folder / 'audit.json').exists() and (folder / 'ungated_mask.nii.gz').exists()
    assert audit['removed_ml']['left'] > 0


def test_workflow_with_agents_uses_two_separate_requests_and_the_critic_never_sees_who_proposed(tmp_path, monkeypatch):
    from sinus_vlm import vlm
    case, mask, _ = make_case(tmp_path)
    calls = []
    def request(config, prompt, images, **kwargs):
        calls.append(dict(prompt=prompt, images=[Path(p).name for p in images], schema=kwargs['output_schema']))
        site = json.loads(prompt.rsplit('Opening table:\n', 1)[1])[0]['site_id']
        if kwargs['output_schema'] is agents.LOCATOR_SCHEMA:
            return json.dumps(dict(sites=[dict(side='left', site_id=site, **answer('E'))], limitations='')), dict(response_id='loc')
        return json.dumps(dict(sites=[dict(side='left', site_id=site, best=2, adjust='none', reason='closes at the wall')],
                               limitations='')), dict(response_id='crit')
    monkeypatch.setattr(vlm, '_request_model', request)
    gated, audit = agents.gate_ostia(case, None, mask, object())
    assert [c['schema'] is agents.LOCATOR_SCHEMA for c in calls] == [True, False]
    assert calls[0]['images'] == ['left_site_001_bands.png'] and calls[1]['images'] == ['left_site_001_options.png']
    assert 'locator' not in calls[1]['prompt'].lower() and 'default' not in calls[1]['prompt'].lower()
    decision = audit['decisions'][0]
    assert decision['final_cut'] == 'E' and decision['rule'] == 'critic_chose_locator' and decision['options_shown'] == ['C', 'E']
    default, _ = gate.apply_gates(mask, gate.plan_gates(case.volume, mask))
    assert gated.sum() <= default.sum() and audit['api_called']
    from PIL import Image
    assert Image.open(tmp_path / 'agent_refinement' / 'ostium_gate' / 'left_site_001_options.png').size == (900, 22 + 2 * 322)


def test_agent_failure_still_produces_the_default_prediction(tmp_path, monkeypatch):
    from sinus_vlm import vlm
    case, mask, _ = make_case(tmp_path)
    def broken(*args, **kwargs):
        raise RuntimeError('service unavailable')
    monkeypatch.setattr(vlm, '_request_model', broken)
    gated, audit = agents.gate_ostia(case, None, mask, object())
    default, _ = gate.apply_gates(mask, gate.plan_gates(case.volume, mask))
    assert np.array_equal(gated, default)
    assert [f['agent'] for f in audit['failures']] == ['ostium_locator', 'ostium_boundary_critic']
    assert audit['decisions'][0]['rule'] == 'default_no_critic'


def test_uncertain_locator_gets_one_second_look_with_axial_views(tmp_path, monkeypatch):
    from sinus_vlm import vlm
    case, mask, _ = make_case(tmp_path)
    seen = []
    def request(config, prompt, images, **kwargs):
        seen.append([Path(p).name for p in images])
        if kwargs['output_schema'] is agents.LOCATOR_SCHEMA:
            first = len([s for s in seen if any('bands' in n for n in s)]) == 1
            row = answer('D', structure='uncertain' if first else 'ostium_infundibulum', confidence=.4 if first else .9)
            return dict(sites=[dict(side='left', site_id=1, **row)], limitations='', need_other_planes=first), dict(response_id='l')
        return dict(sites=[dict(side='left', site_id=1, best=2, adjust='none', reason='')], limitations=''), dict(response_id='c')
    monkeypatch.setattr(vlm, '_request_model', request)
    _, audit = agents.gate_ostia(case, None, mask, object())
    assert seen[1] == ['left_site_001_bands.png', 'left_site_001_bands_axial.png']
    assert audit['view_policy']['escalated'] and audit['decisions'][0]['final_cut'] == 'D'
