from pathlib import Path

from agentic_seg import suite
from agentic_seg.datasets import DATASETS
from agentic_seg.registry import get_task
from agentic_seg.spec import load_task_file


def test_task_files_load():
    files = sorted((Path(__file__).resolve().parent.parent / 'tasks').glob('*.json'))
    assert len(files) >= 7
    for path in files:
        spec = load_task_file(path)
        assert spec.targets and all(t.structure for t in spec.targets)


def test_suite_entries_name_known_tasks_and_dataset_structures():
    for entry in suite.SUITE:
        spec = get_task(entry.task).spec
        labels = DATASETS[entry.dataset].labels
        assert any(t.structure in labels for t in spec.targets), entry


def test_pick_spreads_evenly_and_keeps_short_lists():
    names = [f'c{i:03d}' for i in range(100)]
    picked = suite.pick(names, 5)
    assert picked[0] == 'c000' and picked[-1] == 'c099'
    assert len(set(picked)) == 5
    assert suite.pick(names[:3], 20) == names[:3]


def test_select_by_task_dataset_or_pair():
    assert [e.task for e in suite.select(only='acdc')] == ['cine_mr_ventricles']
    assert all(e.dataset != 'nasalseg' for e in suite.select(skip='nasalseg'))
    assert len(suite.select(only='nasal_cavity@nasalseg')) == 1


def test_collect_and_tables(tmp_path):
    folder = tmp_path / 'xr_lungs__montgomery'
    folder.mkdir()
    (folder / 'per_case.csv').write_text(
        'case,mode,target,status,dice\n'
        'a,default,lung_left,ok,0.8\na,oracle,lung_left,ok,0.9\na,random,lung_left,ok,0.4\n'
        'a,random,lung_left,ok,0.6\na,vlm,lung_left,ok,0.85\n', encoding='utf-8')
    rows = suite.collect(tmp_path)
    assert rows[0]['random'] == 0.5 and abs(rows[0]['efficiency_vlm'] - 0.875) < 0.01
    suite.write_tables(tmp_path, rows)
    assert 'xr_lungs' in (tmp_path / 'suite_summary.md').read_text(encoding='utf-8')


def test_reuse_and_compare(tmp_path):
    src = tmp_path / 'suite'
    (src / 'xr_lungs__montgomery' / 'default' / 'a').mkdir(parents=True)
    (src / 'xr_lungs__montgomery' / 'default' / 'a' / 'report.json').write_text('{}')
    assert suite.reuse_rule_runs(src, tmp_path / 'm1') == 1
    assert (tmp_path / 'm1' / 'xr_lungs__montgomery' / 'default' / 'a' / 'report.json').is_file()
    for name, dice in (('m1', 0.7), ('m2', 0.6)):
        folder = tmp_path / name / 'xr_lungs__montgomery'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'per_case.csv').write_text(
            f'case,mode,target,status,dice\na,default,lung_left,ok,0.5\na,vlm,lung_left,ok,{dice}\n', encoding='utf-8')
    path = suite.compare([tmp_path / 'm1', tmp_path / 'm2'], tmp_path / 'cmp.md')
    text = path.read_text(encoding='utf-8')
    assert 'vlm m1' in text and '0.700' in text and '0.600' in text


def test_oracle_assigns_a_merged_candidate_to_the_target_it_mostly_is():
    """Trachea first in the task, but candidate 1 is mostly right lung: it must go to the lung."""
    from types import SimpleNamespace as N
    from agentic_seg.decision import SelectionDecision
    # 1 = right lung + trachea merged (Dice 0.95 with the lung, 0.05 with the trachea), 2 = lung fragment,
    # 3 = a small piece of trachea (Dice 0.03): the old one-target-at-a-time oracle gave 1 to the trachea
    table = {('trachea', (1,)): 0.05, ('trachea', (3,)): 0.03, ('trachea', (1, 3)): 0.06,
             ('lung', (1,)): 0.95, ('lung', (2,)): 0.02, ('lung', (1, 2)): 0.96}
    overlap = lambda target, ids: table.get((target, tuple(sorted(ids))), 0.0)
    decision = SelectionDecision.__new__(SelectionDecision)
    decision.spec = N(targets=[N(name='trachea', max_parts=2), N(name='lung', max_parts=2)])
    decision.candidates = [dict(id=1), dict(id=2), dict(id=3)]
    decision.overlap = overlap
    decision.clash = {}
    assert decision.oracle() == {'trachea': [3], 'lung': [1, 2]}


def test_two_level_options_offer_the_whole_and_its_parts():
    """Two blobs joined by a thick bridge: one region at the coarse level, two parts at the fine level."""
    import numpy as np
    from types import SimpleNamespace as N
    from agentic_seg import operators as op
    from agentic_seg.decision import SelectionDecision
    from agentic_seg.spec import Proposer, Window
    data = np.zeros((60, 30, 30), np.float32)
    data[5:25, 5:25, 5:25] = 1000; data[35:55, 5:25, 5:25] = 1000; data[25:35, 10:20, 10:20] = 1000
    scan = N(data=data, spacing=np.ones(3), shape=data.shape, affine=np.eye(4))
    spec = N(window=Window(500.0, 2000.0), proposer=Proposer(
        operator='components', grid_mm=1.0, core_mm=3.0, min_ml=0.1, max_ml=100.0, min_extent_mm=2.0,
        exterior='none', split_min_ml=5.0, split_core_mm=7.0))
    components, candidates, grid = op.enumerate_options(scan, spec)
    whole = [c for c in candidates if c.get('split_into')]
    parts = [c for c in candidates if c.get('part_of') is not None]
    assert len(whole) == 1 and len(parts) == 2
    assert set(whole[0]['split_into']) == {p['id'] for p in parts}
    clash = op.conflicts(candidates)
    assert clash[whole[0]['id']] == {p['id'] for p in parts} and clash[parts[0]['id']] == {whole[0]['id']}
    # the oracle gives each part to its own target instead of the whole to one of them
    truth = {'a': np.isin(components, op.members(parts[0])), 'b': np.isin(components, op.members(parts[1]))}
    from agentic_seg import scoring
    overlap = lambda t, ids: scoring.dice(np.isin(components, op.expand(candidates, ids)), truth[t])
    decision = SelectionDecision.__new__(SelectionDecision)
    decision.spec = N(targets=[N(name='a', max_parts=1), N(name='b', max_parts=1)])
    decision.candidates, decision.overlap, decision.clash = candidates, overlap, clash
    assert decision.oracle() == {'a': [parts[0]['id']], 'b': [parts[1]['id']]}


def test_new_unset_settings_do_not_count_as_changed_rules():
    assert suite._same_rules('{"a": 1, "p": {"x": 2}}', '{"a": 1, "p": {"x": 2, "new": null}}')
    assert not suite._same_rules('{"a": 1}', '{"a": 2}')
