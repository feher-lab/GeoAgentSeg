"""Run one task over a dataset folder (``images/`` + ``labels/``, an nnU-Net raw folder or
TotalSegmentator-style case folders; see ``datasets.py``) and summarise per target.

    python -m agentic_seg evaluate --task nasopharynx --dataset NasalSeg --out benchmarks\\agentic_seg\\nasopharynx --limit 3

For every case and mode a folder ``<out>/<mode>/<case>/`` holds the mask, the records
and report.json; ``per_case.csv`` and ``summary.md`` collect the scores. Finished
cases are skipped on a restart. Voxel-identical duplicate scans are run once.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .pipeline import resolve_task, run_task, write_json
from .decision import ORACLE_RULE

FIELDS = ['case', 'mode', 'repeat', 'target', 'status', 'dice', 'hd95_mm', 'assd_mm', 'pred_ml', 'gt_ml',
          'reference_in_window', 'selected_options', 'decisions', 'seconds', 'error']


def _rows(case, mode, report):
    decisions = '; '.join(d['step'] + '=' + json.dumps(d['choice']) + '[' + d['source'] + ']'
                          for d in report.get('decisions', []))
    for name, metric in (report.get('metrics') or {}).items():
        yield dict(case=case, mode=mode, target=name, status=metric.get('status'), dice=metric.get('dice'),
                   hd95_mm=metric.get('hd95_mm'), assd_mm=metric.get('assd_mm'), pred_ml=metric.get('pred_ml'),
                   gt_ml=metric.get('gt_ml'), reference_in_window=metric.get('reference_in_window'),
                   selected_options=json.dumps(report['targets'][name]['selected_options']),
                   decisions=decisions, seconds=report.get('seconds'), error='')


def summarise(rows):
    """{mode: {target: stats}}; a target without a mask counts as Dice 0, as in the sinus evaluation."""
    out = {}
    for mode in sorted({r['mode'] for r in rows}):
        for target in sorted({r['target'] for r in rows if r['mode'] == mode and r['target']}):
            chosen = [r for r in rows if r['mode'] == mode and r['target'] == target and r['status'] != 'both_empty']
            values = np.array([0.0 if r['dice'] is None else float(r['dice']) for r in chosen])
            if not len(values):
                continue
            out.setdefault(mode, {})[target] = dict(
                n=int(len(values)), dice_mean=round(float(values.mean()), 4), dice_median=round(float(np.median(values)), 4),
                dice_min=round(float(values.min()), 4), below_0_5=int((values < 0.5).sum()),
                missed=int(sum(r['status'] == 'missed' for r in chosen)))
    return out


def _case_means(rows, mode, target):
    """{case: Dice} for one mode and target; repeats (mode random) are averaged per case."""
    values = {}
    for r in rows:
        if r['mode'] == mode and r['target'] == target and r['status'] != 'both_empty':
            values.setdefault(r['case'], []).append(0.0 if r['dice'] is None else float(r['dice']))
    return {case: float(np.mean(v)) for case, v in values.items()}


def _bootstrap(diffs, repeats=5000, seed=0):
    diffs = np.asarray(diffs, float)
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, len(diffs), (repeats, len(diffs)))].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


COMPARISONS = (('vlm', 'default', 'model vs rule-based default'),
               ('vlm', 'random', 'model vs random choice'),
               ('vlm', 'vlm_blind', 'model with images vs the same model without images'),
               ('default', 'random', 'rule-based default vs random choice'))


def checkpoint(rows):
    """Paired comparisons pooled over all cases and targets, and the selection efficiency per target.

    Selection efficiency = (mode - random) / (oracle - random): 0 = no better than chance,
    1 = as good as the best option. Undefined when the option set leaves no room (oracle == random).
    """
    modes = {r['mode'] for r in rows}
    targets = sorted({r['target'] for r in rows if r['target']})
    out = dict(pairs=[], efficiency={})
    for a, b, label in COMPARISONS:
        if a not in modes or b not in modes:
            continue
        diffs = []
        for target in targets:
            ma, mb = _case_means(rows, a, target), _case_means(rows, b, target)
            diffs += [ma[c] - mb[c] for c in ma if c in mb]
        if diffs:
            mean, low, high = _bootstrap(diffs)
            out['pairs'].append(dict(a=a, b=b, label=label, n=len(diffs), mean=round(mean, 4), ci_low=round(low, 4),
                                     ci_high=round(high, 4), better=int(sum(d > 0.005 for d in diffs)),
                                     worse=int(sum(d < -0.005 for d in diffs))))
    if {'oracle', 'random'} <= modes:
        for target in targets:
            floor, ceiling = _case_means(rows, 'random', target), _case_means(rows, 'oracle', target)
            room = np.mean([ceiling[c] - floor[c] for c in ceiling if c in floor]) if ceiling else 0.0
            entry = dict(room=round(float(room), 4))
            for mode in ('default', 'vlm', 'vlm_blind'):
                got = _case_means(rows, mode, target)
                gain = [got[c] - floor[c] for c in got if c in floor]
                if gain and room > 0.02:
                    entry[mode] = round(float(np.mean(gain) / room), 3)
            out['efficiency'][target] = entry
    return out


def checkpoint_markdown(result):
    lines = []
    if result['pairs']:
        lines += ['', '## Does the choice help? (paired, pooled over cases and targets)', '',
                  'Mean Dice difference with a 95 % bootstrap interval; better / worse = pairs that differ by more than 0.005.', '',
                  '| comparison | pairs | mean difference | 95 % interval | better | worse |', '|---|---|---|---|---|---|']
        for p in result['pairs']:
            lines.append(f"| {p['label']} | {p['n']} | {p['mean']:+.3f} | [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}] | {p['better']} | {p['worse']} |")
    if result['efficiency']:
        lines += ['', '## Selection efficiency per target', '',
                  '(mode - random) / (oracle - random): 0 = chance, 1 = the best option. `room` = oracle - random; '
                  'with room below 0.02 the option set leaves nothing to choose and no value is given.', '',
                  '| target | room | default | vlm | vlm_blind |', '|---|---|---|---|---|']
        for target, e in result['efficiency'].items():
            cell = lambda k: f"{e[k]:.2f}" if k in e else '-'
            lines.append(f"| {target} | {e['room']:.3f} | {cell('default')} | {cell('vlm')} | {cell('vlm_blind')} |")
    if lines:
        lines += ['', 'With 15-20 cases these numbers show the direction and the rough size of an effect, '
                  'not differences of a few hundredths.']
    return lines


def summary_markdown(task, dataset, summary, failures, rows=None):
    lines = [f'# {task.spec.title}', '', f'Task `{task.name}` on `{dataset}`. Dice per target; a missing mask counts as 0.', '',
             '| mode | target | n | mean | median | min | < 0.5 | missed |', '|---|---|---|---|---|---|---|---|']
    for mode, targets in summary.items():
        for target, s in targets.items():
            lines.append(f"| {mode} | {target} | {s['n']} | {s['dice_mean']:.3f} | {s['dice_median']:.3f} | "
                         f"{s['dice_min']:.3f} | {s['below_0_5']} | {s['missed']} |")
    lines += ['', '`default` = no model, rule-based defaults. `oracle` = best available option at every decision '
              '(ceiling of the option sets, not a method). `vlm` = the configured model chooses. `random` = a random '
              'option at every decision, then the same controller checks (floor; n counts every repeat). '
              '`vlm_blind` = same model and prompt without images.']
    if rows:
        lines += checkpoint_markdown(checkpoint(rows))
    if failures:
        lines += ['', f'{len(failures)} run(s) failed: ' + ', '.join(f"{f['case']} ({f['mode']})" for f in failures)]
    if task.spec.notes:
        lines += ['', 'Task note: ' + task.spec.notes]
    return '\n'.join(lines) + '\n'


def evaluate(task, dataset, output, *, modes=('default', 'oracle'), limit=None, cases=None, exclude=None,
             model_config=None, allow_upload=False, labels=None, kind=None, random_repeats=5, progress=print):
    from .datasets import open_dataset, parse_overrides
    task = resolve_task(task)
    if getattr(task, 'legacy', False):
        raise ValueError('The complete sinus pipeline has its own dataset runner: use python -m sinus_vlm.evaluate / python -m sinus_vlm.benchmark.')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    _, found = open_dataset(dataset, kind, parse_overrides(labels))
    if cases:
        wanted = set(cases)
        found = [c for c in found if c['case'] in wanted]
    if exclude:
        found = [c for c in found if c['case'] not in set(exclude)]
    if limit:
        found = found[:int(limit)]
    if not found:
        raise ValueError('No case matches the request.')
    rows, failures = [], []
    for case in found:
        runs = [(mode, None) for mode in modes if mode != 'random']
        if 'random' in modes:
            runs += [('random', k) for k in range(int(random_repeats))]
        for mode, repeat in runs:
            folder = output / mode / case['case'] if repeat is None else output / mode / f'seed{repeat}' / case['case']
            try:
                report = None
                if (folder / 'report.json').is_file():
                    report = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
                    if (mode == 'oracle' and report.get('framework') == 'agentic_seg'
                            and report.get('oracle_rule') != ORACLE_RULE):
                        report = None              # made by the old one-target-at-a-time oracle: redo
                if report is None:
                    report = run_task(task, case['image'], folder, mode=mode, model_config=model_config,
                                      allow_upload=allow_upload, reference=case['reference'], seed=repeat or 0)
                new = [dict(r, repeat=repeat) for r in _rows(case['case'], mode, report)]
                rows += new
                tag = mode if repeat is None else f'{mode} seed {repeat}'
                progress(f"{case['case']} {tag}: " + ', '.join(f"{r['target']} {r['dice']}" for r in new))
            except Exception as error:      # one unreadable case must not stop a long run
                failures.append(dict(case=case['case'], mode=mode, error=str(error)[:300]))
                rows.append(dict(case=case['case'], mode=mode, target='', status='failed', error=str(error)[:300]))
                progress(f"{case['case']} {mode}: FAILED {error}")
    with open(output / 'per_case.csv', 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({k: row.get(k) for k in FIELDS} for row in rows)
    good = [r for r in rows if r['status'] != 'failed']
    summary = summarise(good)
    write_json(output / 'summary.json', dict(task=task.name, dataset=str(dataset), cases=len(found),
                                             modes=list(modes), summary=summary, checkpoint=checkpoint(good),
                                             failures=failures))
    (output / 'summary.md').write_text(summary_markdown(task, dataset, summary, failures, good), encoding='utf-8')
    return summary
