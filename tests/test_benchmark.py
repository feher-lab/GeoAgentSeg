"""Model benchmark: same random cases for every model, detailed report, one failing model does not lose the rest."""
import csv
import json

from sinus_vlm import benchmark


def fake_evaluation(folder, cases, dice, fail_case=None):
    folder.mkdir(parents=True)
    rows = []
    for case in cases:
        for stage, bonus in (('oracle', .01), ('unpruned', -.03), ('final', 0)):
            for side in ('left', 'right'):
                missed = stage == 'final' and case == fail_case and side == 'left'
                rows.append(dict(case=case, stage=stage, side=side, status='missed' if missed else 'ok', gt_ml=12.0,
                                 pred_ml=0 if missed else 11.5, small_gt=False, dice='' if missed else dice + bonus, iou=.8,
                                 precision=.95, recall=.9, hd95_mm=1.5, assd_mm=.4, volume_diff_ml=-.5, volume_diff_pct=-4.2,
                                 laterality_swapped=False))
        run = folder / case / 'run' / 'logs'; run.mkdir(parents=True)
        (run / 'run.json').write_text(json.dumps(dict(api_call_count=9, duration_seconds=61.2)))
        (run / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in (
            dict(event='api_call_completed', usage=dict(input_tokens=1000, output_tokens=200)),
            dict(event='api_call_completed', data=dict(usage=dict(prompt_tokens=500, completion_tokens=100))),
            dict(event='api_call_failed'))))
    with (folder / 'per_case.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(dict(
        identification=dict(left=dict(n=len(cases), correct=len(cases) - 1), right=dict(n=len(cases), correct=len(cases))),
        cases=[dict(case=c, seconds=70.0, run_error='RuntimeError: boom' if c == fail_case else None) for c in cases])))


def test_random_cases_are_reproducible(tmp_path, monkeypatch):
    found = [dict(case=f'P{i:03d}', duplicate_of=None) for i in range(1, 41)] + [dict(case='P999', duplicate_of='P001')]
    monkeypatch.setattr(benchmark, 'find_cases', lambda dataset: found)
    first = benchmark.pick_cases('x', 15, 7)
    assert len(first) == 15 and first == benchmark.pick_cases('x', 15, 7) and first != benchmark.pick_cases('x', 15, 8)
    assert 'P999' not in benchmark.pick_cases('x', 100, 7) and len(benchmark.pick_cases('x', 100, 7)) == 40


def test_report_compares_models_and_survives_a_model_that_did_not_run(tmp_path):
    cases = ['P003', 'P010']
    fake_evaluation(tmp_path / 'a', cases, .93)
    fake_evaluation(tmp_path / 'b', cases, .88, fail_case='P010')
    results = [benchmark.collect(dict(model='model-a', file='a.json'), tmp_path / 'a'),
               benchmark.collect(dict(model='model-b', file='b.json'), tmp_path / 'b'),
               benchmark.collect(dict(model='model-c', file='c.json'), tmp_path / 'missing')]
    a, b, c = (r['final'] for r in results)
    assert a['dice']['mean'] == .93 and a['sides'] == 4 and a['missed_sides'] == 0 and a['input_tokens'] == 3000
    assert b['missed_sides'] == 1 and b['dice']['mean'] == round(.88 * 3 / 4, 3) and b['dice_when_segmented']['mean'] == .88
    assert b['failed_cases'] == 1 and b['identification'] == dict(left='1/2', right='2/2') and b['failed_api_calls'] == 2
    assert c == {} and results[2]['error'].startswith('no results')
    meta = dict(started='2026-11-10T22:40:00', dataset='NasalSeg', seed=1, cases=cases,
                skipped=[dict(file='x.json', reason='"model" still holds the template placeholder.')])
    benchmark.write_report(tmp_path, meta, results)
    report = (tmp_path / 'benchmark_report.md').read_text(encoding='utf-8')
    assert '| model-a | 4 | 0.930 |' in report and 'missed / 0.880 ⚠' in report and 'not run: no results' in report
    assert 'x.json' in report and '## 3. Dice after each stage' in report and 'RuntimeError: boom' in report
    rows = list(csv.DictReader((tmp_path / 'per_case.csv').open(encoding='utf-8-sig')))
    assert len(rows) == 8 and {r['model'] for r in rows} == {'model-a', 'model-b'}
    saved = json.loads((tmp_path / 'benchmark_summary.json').read_text(encoding='utf-8'))
    assert saved['models'][0]['final']['dice']['mean'] == .93 and 'rows' not in saved['models'][0]


def test_timing_is_recorded_per_case_per_stage_and_per_call(tmp_path):
    run = tmp_path / 'm' / 'P001' / 'run' / 'logs'; run.mkdir(parents=True)
    events = [dict(event='run_started', time_utc='2026-11-11T19:30:00+00:00', elapsed_seconds=0, data={}),
              dict(event='stage_started', elapsed_seconds=1, data=dict(stage='maxillary_identifier')),
              dict(event='api_call_started', elapsed_seconds=1, data=dict(call_id='0001')),
              dict(event='api_call_completed', elapsed_seconds=22, data=dict(call_id='0001', duration_seconds=20.7, normalized_metadata=dict(
                  finish_reason='stop', usage=dict(prompt_tokens=4105, completion_tokens=3222, completion_tokens_details=dict(reasoning_tokens=3074)))))
              , dict(event='stage_completed', elapsed_seconds=22, data=dict(stage='maxillary_identifier', duration_seconds=21.0)),
              dict(event='stage_started', elapsed_seconds=23, data=dict(stage='ostium_gate')),
              dict(event='api_call_started', elapsed_seconds=24, data=dict(call_id='0002')),
              dict(event='api_call_failed', elapsed_seconds=300, data=dict(call_id='0002', duration_seconds=120.8, error=dict(type='KeyboardInterrupt', message=''))),
              dict(event='stage_failed', elapsed_seconds=300, data=dict(stage='ostium_gate', duration_seconds=277)),
              dict(event='run_finished', time_utc='2026-11-11T19:35:00+00:00', elapsed_seconds=308, data=dict(status='failed'))]
    (run / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    (tmp_path / 'm' / 'P001' / 'run_incomplete_1' / 'logs').mkdir(parents=True)
    (tmp_path / 'm' / 'P001' / 'run_incomplete_1' / 'logs' / 'events.jsonl').write_text(json.dumps(dict(event='x', elapsed_seconds=50, data={})))
    timing = benchmark.timing_of(tmp_path / 'm' / 'P001' / 'run')
    assert timing['total_seconds'] == 308 and timing['model_seconds'] == 141.5 and timing['local_seconds'] == 166.5
    assert [c['stage'] for c in timing['calls']] == ['maxillary_identifier', 'ostium_gate']
    assert timing['calls'][0]['reasoning'] == 3074 and timing['calls'][1]['error'].startswith('KeyboardInterrupt')
    rows, calls = benchmark.write_timing(tmp_path / 'm', 'deepseek-flash', ['P001', 'P002'])
    assert rows[0]['maxillary_identifier_seconds'] == 21.0 and rows[0]['ostium_gate_seconds'] == 277
    assert rows[0]['earlier_incomplete_attempts'] == 1 and rows[0]['earlier_attempts_seconds'] == 50
    assert rows[1]['status'] == 'not run' and len(calls) == 2
    assert (tmp_path / 'm' / 'timing_cases.csv').exists() and (tmp_path / 'm' / 'timing_calls.csv').exists()


def test_only_runs_the_selected_models_and_still_reports_the_others(tmp_path, monkeypatch):
    import sinus_vlm.evaluate as evaluate
    ran = []
    monkeypatch.setattr(benchmark, 'model_files', lambda configs: ([dict(file=f'{n}.json', path=f'{n}.json', model=n, provider='x')
                                                                      for n in ('a', 'b', 'c')], []))
    monkeypatch.setattr(evaluate, 'run_evaluation', lambda dataset, folder, **kw: (ran.append(folder.name), fake_evaluation(folder, kw['cases'], .9)))
    fake_evaluation(tmp_path / 'out' / 'b', ['P001'], .8)
    benchmark.run('ds', 'cfg', tmp_path / 'out', cases=['P001'], only={'a'}, progress=lambda *a: None)
    assert ran == ['a']
    report = (tmp_path / 'out' / 'benchmark_report.md').read_text(encoding='utf-8')
    assert '| a | 2 | 0.900 |' in report and '| b | 2 | 0.800 |' in report and 'Still running - not finished yet: c' in report


def test_parallel_runs_every_selected_model_and_reports_in_order(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import sinus_vlm.evaluate as evaluate
    ran = []
    monkeypatch.setattr(benchmark, 'model_files', lambda configs: ([dict(file=f'{n}.json', path=f'{n}.json', model=n, provider='x')
                                                                      for n in ('a', 'b', 'c', 'd')], []))
    monkeypatch.setattr(evaluate, 'run_evaluation', lambda dataset, folder, **kw: (ran.append(folder.name), fake_evaluation(folder, kw['cases'], .9)))
    fake_evaluation(tmp_path / 'out' / 'd', ['P001'], .8)
    benchmark.run('ds', 'cfg', tmp_path / 'out', cases=['P001'], only=['c', 'a', 'b'], parallel=3,
                  executor_factory=ThreadPoolExecutor, progress=lambda *a: None)
    assert sorted(ran) == ['a', 'b', 'c']
    report = (tmp_path / 'out' / 'benchmark_report.md').read_text(encoding='utf-8')
    assert report.index('| c | 2 | 0.900 |') < report.index('| a | 2 | 0.900 |') < report.index('| d | 2 | 0.800 |')


def test_tokens_are_counted_for_gemini_and_claude_too(tmp_path):
    run = tmp_path / 'P001' / 'run' / 'logs'; run.mkdir(parents=True)
    gemini = dict(promptTokenCount=5288, candidatesTokenCount=189, totalTokenCount=6063, thoughtsTokenCount=586,
                  promptTokensDetails=[dict(modality='IMAGE', tokenCount=3192), dict(modality='TEXT', tokenCount=2096)])
    claude = dict(input_tokens=7663, cache_read_input_tokens=0, output_tokens=1033, output_tokens_details=dict(thinking_tokens=652))
    events = [dict(event='api_call_started', data=dict(call_id='1')),
              dict(event='api_call_completed', data=dict(call_id='1', duration_seconds=3, normalized_metadata=dict(usage=gemini))),
              dict(event='api_call_started', data=dict(call_id='2')),
              dict(event='api_call_completed', data=dict(call_id='2', duration_seconds=3, normalized_metadata=dict(usage=claude)))]
    (run / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    calls = benchmark.timing_of(tmp_path / 'P001' / 'run')['calls']
    assert (calls[0]['input'], calls[0]['output'], calls[0]['reasoning']) == (5288, 189 + 586, 586)
    assert (calls[1]['input'], calls[1]['output'], calls[1]['reasoning']) == (7663, 1033, 652)
    use = benchmark.usage_of(tmp_path / 'P001' / 'run')
    assert use['input'] == 5288 + 7663 and use['output'] == 189 + 586 + 1033


def test_report_can_be_rebuilt_without_running_anything(tmp_path):
    cases = ['P003', 'P010']
    fake_evaluation(tmp_path / 'a', cases, .93)
    (tmp_path / 'benchmark_plan.json').write_text(json.dumps(dict(
        started='2026-11-10T22:40:00', dataset='NasalSeg', seed=1, cases=cases, skipped=[],
        models=[dict(file='a.json', model='model-a', provider='x'), dict(file='gone.json', model='gone', provider='x')])))
    results = benchmark.rebuild_report(tmp_path, progress=lambda *_: None)
    assert [r['model'] for r in results] == ['model-a'] and results[0]['final']['input_tokens'] == 3000
    assert '| model-a | 4 | 0.930 |' in (tmp_path / 'benchmark_report.md').read_text(encoding='utf-8')
