"""Coronal-first image policy: other planes only after an uncertain coronal reading."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image

from sinus_vlm import vlm
from sinus_vlm.config import APIConfig
from sinus_vlm.domain import CaseSelection
from sinus_vlm.lobe_review import prune_lobes
from sinus_vlm.view_policy import CONFIDENCE_FLOOR, selection_trigger
from sinus_vlm.visuals import candidate_pages


def config():
    return APIConfig('dummy-view-key', 'https://example.invalid/v1', 'vision', True, 30, 'openai', 'chat-completions')


def images(tmp_path, *names):
    paths = []
    for name in names:
        path = tmp_path / name
        path.write_bytes(b'png')
        paths.append(path)
    return paths


def answer(*rows, more=False):
    return json.dumps(dict(selections=[dict(side=s, candidate_id=i, confidence=c, reason='r') for s, i, c in rows],
                           limitations='x', need_other_planes=more))


def run_identifier(tmp_path, monkeypatch, replies):
    calls = []
    def request(cfg, prompt, paths, **kwargs):
        calls.append((prompt, [p.name for p in paths]))
        return replies[len(calls) - 1], dict(response_id=f'id{len(calls)}', usage={'total_tokens': 5})
    monkeypatch.setattr(vlm, '_request_model', request)
    coronal = images(tmp_path, 'candidates_01.png')
    extra = images(tmp_path, 'candidates_triplanar_01.png')
    candidates = [dict(id=1), dict(id=2), dict(id=3)]
    selected, meta = vlm.select_with_vlm(candidates, coronal, config(), supplementary_image_paths=extra)
    return selected, meta, calls


def test_confident_coronal_identification_uses_one_coronal_request(tmp_path, monkeypatch):
    selected, meta, calls = run_identifier(tmp_path, monkeypatch, [answer(('left', 1, .9), ('right', 2, .85))])
    assert len(calls) == 1 and calls[0][1] == ['candidates_01.png']
    assert 'CORONAL' in calls[0][0] and 'second look' not in calls[0][0]
    assert not meta['view_policy']['escalated'] and meta['view_policy']['planes_supplied'] == ['coronal']
    assert [s['candidate_id'] for s in selected] == [1, 2]


def test_low_confidence_abstention_or_request_triggers_one_second_look(tmp_path, monkeypatch):
    cases = [
        [answer(('left', 1, .9), ('right', 2, CONFIDENCE_FLOOR - .1)), 'low_confidence:right'],
        [answer(('left', 1, .9)), 'side_abstained_on_coronal'],
        [answer(('left', 1, .9), ('right', 2, .9), more=True), 'model_requested_other_planes'],
    ]
    for index, (first, trigger) in enumerate(cases):
        folder = tmp_path / str(index); folder.mkdir()
        selected, meta, calls = run_identifier(folder, monkeypatch, [first, answer(('left', 1, .9), ('right', 3, .8))])
        assert len(calls) == 2 and calls[1][1] == ['candidates_01.png', 'candidates_triplanar_01.png']
        assert 'second look' in calls[1][0]
        assert meta['view_policy']['escalated'] and meta['view_policy']['trigger'] == trigger
        assert meta['response_ids'] == ['id1', 'id2'] and meta['usage']['total_tokens'] == 10
        assert [s['candidate_id'] for s in selected] == [1, 3]


def test_trigger_rules():
    both = [dict(side='left', confidence=.9), dict(side='right', confidence=None)]
    assert selection_trigger({}, both) is None
    assert selection_trigger({'need_other_planes': True}, both) == 'model_requested_other_planes'


def test_candidate_sheets_are_coronal_with_triplanar_supplement(tmp_path):
    data = np.full((40, 40, 30), 500.0); data[5:15, 10:30, 8:20] = -900
    components = np.zeros((20, 20, 15), np.int32); components[2:7, 5:15, 4:10] = 1
    v = SimpleNamespace(small=data[::2, ::2, ::2], spacing=np.ones(3), stride=np.array([2, 2, 2]))
    candidate = dict(id=1, volume_ml=1.0, center_ras_mm=[0, 0, 0], center_voxel=[9, 19, 13],
                     bbox_voxel=[[4, 10, 8], [14, 30, 20]])
    coronal = candidate_pages(v, components, [candidate], tmp_path / 'views')
    extra = candidate_pages(v, components, [candidate], tmp_path / 'views' / 'supplementary', planes='triplanar')
    assert [p.name for p in coronal] == ['candidates_01.png'] and [p.name for p in extra] == ['candidates_triplanar_01.png']
    assert Image.open(coronal[0]).size == Image.open(extra[0]).size == (960, 322)


def test_lobe_agent_escalates_only_when_it_asks(tmp_path, monkeypatch):
    from test_lobes import sinus_with
    calls = []
    def fake(cfg, prompt, paths, output_schema=None):
        calls.append([p.name for p in paths])
        table = json.loads(prompt.split('Lobe table:\n', 1)[1])
        return json.dumps(dict(decisions=[dict(side=r['side'], lobe_id=r['lobe_id'], action='drop', reason='t')
                                          for r in table], limitations='x', need_other_planes=len(calls) == 1)), \
            dict(response_id=f'l{len(calls)}')
    monkeypatch.setattr(vlm, '_request_model', fake)
    v, mask = sinus_with(tmp_path, recess=True)
    out = tmp_path / 'out'; out.mkdir()
    case = SimpleNamespace(volume=v, candidates=[dict(id=1, method='watershed')], options=SimpleNamespace(output=out))
    pruned, audit = prune_lobes(case, CaseSelection([dict(side='left', candidate_id=1)], {}), mask, config=object())
    assert len(calls) == 2 and not any('triplanar' in n for n in calls[0])
    assert any('triplanar' in n for n in calls[1])
    assert audit['view_policy']['escalated'] and pruned[20, 25, 40] == 0
