"""Lobe pruning tool, LobeReviewAgent contract and the laterality gate."""
import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from sinus_vlm import lobes as lobe_tool
from sinus_vlm import vlm
from sinus_vlm.core import load_volume
from sinus_vlm.domain import CaseSelection
from sinus_vlm.engine import check_laterality
from sinus_vlm.lobe_review import parse_decisions, prune_lobes


def volume(tmp_path, data):
    img = nib.Nifti1Image(data.astype(np.float32), np.eye(4))
    img.header.set_xyzt_units('mm')
    nib.save(img, tmp_path / 'ct.nii.gz')
    return load_volume(tmp_path / 'ct.nii.gz')


def sinus_with(tmp_path, *, leak=True, recess=False):
    """Left sinus (label 1): 20 mm cube main lobe + optional attached lobes."""
    data = np.full((70, 60, 60), 40.0)
    mask = np.zeros(data.shape, np.uint8)
    mask[10:30, 15:35, 10:30] = 1                       # main lobe
    if leak:
        mask[30:32, 24:26, 24:26] = 1                   # 2 mm neck, superior-medial
        mask[32:39, 21:28, 21:28] = 1                   # small shallow leak cell (0.34 mL)
    if recess:
        mask[18:22, 24:26, 30:32] = 1                   # narrow neck
        mask[12:28, 17:33, 32:46] = 1                   # deep, large recess
    data[mask > 0] = -1000
    return volume(tmp_path, data), mask


def test_small_shallow_leak_is_dropped_by_the_tool(tmp_path):
    v, mask = sinus_with(tmp_path)
    plans = lobe_tool.plan_lobes(v, mask)
    lobes = plans['left'].lobes
    assert len(lobes) == 1 and lobes[0]['category'] == 'auto_drop' and 'medial' in lobes[0]['position']
    pruned, audit = lobe_tool.apply_lobe_plan(mask, plans)
    assert pruned[33:39, 22:27, 22:27].sum() == 0 and pruned[12:28, 17:33, 12:28].all()
    assert audit['left']['lobes'][0]['decided_by'] == 'tool_default'
    assert mask[33, 24, 24] == 1  # input untouched


def test_large_deep_lobe_is_ambiguous_kept_by_default_and_only_it_is_reviewable(tmp_path):
    v, mask = sinus_with(tmp_path, recess=True)
    plans = lobe_tool.plan_lobes(v, mask)
    by_category = {lobe['category']: lobe for lobe in plans['left'].lobes}
    assert set(by_category) == {'auto_drop', 'ambiguous'}
    kept, _ = lobe_tool.apply_lobe_plan(mask, plans)
    assert kept[20, 25, 40] == 1
    ambiguous = by_category['ambiguous']['lobe_id']
    dropped, audit = lobe_tool.apply_lobe_plan(mask, plans, {('left', ambiguous): 'drop'})
    assert dropped[20, 25, 40] == 0 and dropped[20, 25, 20] == 1
    with pytest.raises(ValueError, match='Only ambiguous'):
        lobe_tool.apply_lobe_plan(mask, plans, {('left', by_category['auto_drop']['lobe_id']): 'keep'})
    with pytest.raises(ValueError, match='unknown lobe'):
        lobe_tool.apply_lobe_plan(mask, plans, {('right', 99): 'drop'})


def test_removal_budget_protects_the_side(tmp_path, monkeypatch):
    v, mask = sinus_with(tmp_path, recess=True)
    monkeypatch.setattr(lobe_tool, 'MAX_REMOVED_FRACTION', 0.01)
    plans = lobe_tool.plan_lobes(v, mask)
    pruned, audit = lobe_tool.apply_lobe_plan(mask, plans)
    assert np.array_equal(pruned, mask)
    assert {row['decided_by'] for row in audit['left']['lobes']} == {'budget_limit', 'tool_default'}


def test_agent_answers_are_strictly_validated():
    allowed = {('left', 3)}
    assert parse_decisions('{"decisions":[{"side":"left","lobe_id":3,"action":"drop","reason":"ethmoid"}],'
                           '"limitations":"x"}', allowed) == {('left', 3): 'drop'}
    for bad in ('{"decisions":[{"side":"left","lobe_id":4,"action":"drop","reason":"r"}],"limitations":"x"}',
                '{"decisions":[{"side":"left","lobe_id":3,"action":"grow","reason":"r"}],"limitations":"x"}',
                '{"decisions":[]}'):
        with pytest.raises(ValueError):
            parse_decisions(bad, allowed)


def _case(tmp_path, v, candidates):
    out = tmp_path / 'out'; out.mkdir(exist_ok=True)
    return SimpleNamespace(volume=v, candidates=candidates, options=SimpleNamespace(output=out))


def test_agent_called_only_for_ambiguous_lobes(tmp_path, monkeypatch):
    calls = []

    def fake(config, prompt, images, output_schema=None):
        calls.append(prompt)
        table = json.loads(prompt.split('Lobe table:\n', 1)[1])
        return json.dumps(dict(decisions=[dict(side=r['side'], lobe_id=r['lobe_id'], action='drop', reason='test')
                                          for r in table], limitations='synthetic')), dict(model='fake')
    monkeypatch.setattr(vlm, '_request_model', fake)
    selection = CaseSelection([dict(side='left', candidate_id=1)], {})
    candidates = [dict(id=1, method='watershed')]
    (tmp_path / 'a').mkdir()
    v, mask = sinus_with(tmp_path / 'a')
    pruned, audit = prune_lobes(_case(tmp_path / 'a', v, candidates), selection, mask, config=object())
    assert not calls and not audit['api_called'] and pruned.sum() < mask.sum()
    (tmp_path / 'b').mkdir()
    v, mask = sinus_with(tmp_path / 'b', recess=True)
    case = _case(tmp_path / 'b', v, candidates)
    pruned, audit = prune_lobes(case, selection, mask, config=object())
    assert len(calls) == 1 and audit['api_called'] and pruned[20, 25, 40] == 0
    assert (case.options.output / 'agent_refinement' / 'lobe_pruning' / 'unpruned_mask.nii.gz').exists()
    assert prune_lobes(_case(tmp_path / 'b', v, [dict(id=1, method='opening')]), selection, mask)[1] is None


def test_laterality_gate_rejects_swapped_sides():
    case = SimpleNamespace(candidates=[dict(id=1, center_ras_mm=[-30, 0, 0]), dict(id=2, center_ras_mm=[30, 0, 0])])
    check_laterality(case, CaseSelection([dict(side='left', candidate_id=1), dict(side='right', candidate_id=2)]))
    with pytest.raises(ValueError, match='laterality'):
        check_laterality(case, CaseSelection([dict(side='left', candidate_id=2), dict(side='right', candidate_id=1)]))
