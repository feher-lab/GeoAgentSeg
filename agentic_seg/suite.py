"""The benchmark suite: every task on its dataset, the same modes, one summary table.

Each entry names a task, the registered dataset it runs on and the cases its rules were
tuned on (left out of the test). The test cases are picked evenly over the sorted case
list, so a dataset ordered patient x view x phase (CAMUS, ACDC) is not cut to a few
patients. Results of finished cases are kept, so an interrupted run continues.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Entry:
    task: str
    dataset: str
    dev_cases: tuple = ()        # cases the rules were tuned on: never test cases
    tuned: bool = True           # False: the rules were not adjusted on this dataset at all
    group: str = ''              # 'air' (air / gas cavity) or 'soft' (soft tissue, fluid, lesion)
    note: str = ''


SUITE = (
    Entry('nasal_cavity', 'nasalseg', ('P001', 'P005', 'P008'), group='air',
          note='CT, nasal cavity left / right'),
    Entry('nasal_airway', 'nasalseg', ('P001', 'P005', 'P008'), group='air',
          note='CT, nasal cavities and pharynx'),
    Entry('pharyngeal_airway_cbct', 'toothfairy', (), tuned=False, group='air',
          note='CBCT, pharyngeal airway'),
    Entry('ct_lungs_trachea_split', 'totalsegmentator', ('s0344', 's1082', 's1267'), group='air',
          note='CT, lungs and trachea (two-level options)'),
    Entry('xr_lungs', 'montgomery', ('MCUCXR_0001_0', 'MCUCXR_0002_0'), group='air',
          note='chest radiograph (2D), lung fields'),
    Entry('ct_covid_infection', 'covid19_ct', ('coronacases_001', 'radiopaedia_4_85506_1'), group='soft',
          note='CT, COVID-19 ground-glass opacity / consolidation'),
    Entry('echo_lv_la', 'camus', ('patient0001_2CH_ED', 'patient0002_4CH_ED', 'patient0003_2CH_ES'), group='soft',
          note='echocardiography (2D), LV cavity and left atrium'),
    Entry('cine_mr_ventricles', 'acdc', ('patient001_ED', 'patient002_ED', 'patient049_ED'), group='soft',
          note='cine MRI, LV and RV cavity'),
    Entry('mr_left_atrium', 'msd_heart', ('la_003', 'la_017', 'la_021'), group='soft',
          note='3D MRI, left atrium'),
    Entry('mr_brain_tumour_flair', 'msd_brain', ('BRATS_001', 'BRATS_154', 'BRATS_484'), group='soft',
          note='FLAIR MRI, whole glioma'),
    Entry('mr_t2_kidneys_spleen', 'chaos_t2', ('t2_1', 't2_3'), group='soft',
          note='T2 MRI, kidneys and spleen'),
)
BY_NAME = {f'{e.task}@{e.dataset}': e for e in SUITE}


def entry_name(entry):
    return f'{entry.task}@{entry.dataset}'


def dataset_root(entry, base):
    """Folder of the entry's dataset: under ``base`` (<data root>); NasalSeg also in the sinus project."""
    from .datasets import DATASETS
    spec = DATASETS[entry.dataset]
    tried = [Path(base) / (spec.folder or spec.name)]
    if entry.dataset == 'nasalseg' and os.environ.get('SINUS_PROJECT'):
        tried.append(Path(os.environ['SINUS_PROJECT']) / 'NasalSeg')
    for folder in tried:
        if folder.is_dir():
            return folder
    return None


def pick(names, n):
    """``n`` names spread evenly over the sorted list (all of them when there are fewer)."""
    names = sorted(names)
    if n is None or len(names) <= n:
        return names
    return [names[int(round(i))] for i in np.linspace(0, len(names) - 1, int(n))]


def select(only=None, skip=None):
    def matches(entry, items):
        return any(item in (entry.task, entry.dataset, entry_name(entry)) for item in items)
    only = [s.strip() for s in (only or '').split(',') if s.strip()]
    skip = [s.strip() for s in (skip or '').split(',') if s.strip()]
    return [e for e in SUITE if (not only or matches(e, only)) and not matches(e, skip)]


def plan(base, entries, n):
    """[(entry, root, test case names)]; entries without data come back with root None."""
    from .datasets import open_dataset
    out = []
    for entry in entries:
        root = dataset_root(entry, base)
        if root is None:
            out.append((entry, None, [], 'dataset folder not found'))
            continue
        try:
            _, cases = open_dataset(root, entry.dataset)
        except Exception as error:      # one missing dataset must not stop the suite
            out.append((entry, root, [], f'cannot open: {error}'))
            continue
        names = [c['case'] for c in cases if c['case'] not in set(entry.dev_cases)]
        out.append((entry, root, pick(names, n), ''))
    return out


RULE_MODES = ('random', 'default', 'oracle')


def reuse_rule_runs(source, target):
    """Copy finished random / default / oracle runs of ``source`` into ``target``: they do
    not depend on the model, so a second model's suite does not compute them again."""
    import shutil
    source, target = Path(source), Path(target)
    if not source.is_dir() or source.resolve() == target.resolve():
        return 0
    copied = 0
    for task_dir in source.iterdir():
        for mode in RULE_MODES:
            if (task_dir / mode).is_dir():
                shutil.copytree(task_dir / mode, target / task_dir.name / mode, dirs_exist_ok=True)
                copied += 1
    return copied


def spec_fingerprint(task):
    """Text that changes whenever the task's rules change (window, proposer, targets, priors)."""
    import dataclasses
    import json
    from .registry import get_task
    spec = getattr(get_task(task), 'spec', None)
    if spec is None:
        return ''
    return json.dumps(dataclasses.asdict(spec), sort_keys=True, default=str)


def _same_rules(old, new):
    """Compare two fingerprints, ignoring settings that are unset (None): adding a new optional
    setting to the code must not count as a change of every task's rules."""
    import json

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if v is not None}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value
    try:
        return strip(json.loads(old)) == strip(json.loads(new))
    except ValueError:
        return old == new


def _retire_if_changed(folder, task, progress):
    """Results made with different rules are moved aside (never deleted) so they are recomputed."""
    import time
    stamp = folder / 'task_spec.json'
    current = spec_fingerprint(task)
    if folder.is_dir() and any(folder.iterdir()):
        old = stamp.read_text(encoding='utf-8') if stamp.is_file() else None
        if old is not None and not _same_rules(old, current) or old is None and folder.joinpath('per_case.csv').is_file() and \
                task in RULES_CHANGED_AFTER_FIRST_RUN:
            target = folder.with_name(folder.name + '_old_' + time.strftime('%Y%m%d-%H%M%S'))
            folder.rename(target)
            progress(f'{folder.name}: task rules changed; earlier results moved to {target.name}')
    folder.mkdir(parents=True, exist_ok=True)
    stamp.write_text(current, encoding='utf-8')


# Tasks whose rules changed after the first suite run (2026-11-29), whose folders carry no stamp yet.
RULES_CHANGED_AFTER_FIRST_RUN = {'mr_t2_kidneys_spleen', 'mr_brain_tumour_flair', 'mr_left_atrium', 'cine_mr_ventricles', 'echo_lv_la'}


def run_suite(base, out, *, n=20, modes=('random', 'default', 'oracle', 'vlm', 'vlm_blind'), only=None, skip=None,
              model_config=None, allow_upload=False, random_repeats=5, dry_run=False, reuse_from=None, progress=print):
    from .evaluate import evaluate
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if reuse_from and not dry_run:
        reuse_rule_runs(reuse_from, out)
    jobs = plan(base, select(only, skip), n)
    for entry, root, names, problem in jobs:
        progress(f'{entry_name(entry):42s} {len(names):3d} cases  {problem or root}')
    if dry_run:
        return jobs
    for entry, root, names, problem in jobs:
        if problem or not names:
            continue
        progress(f'\n===== {entry_name(entry)}  ({entry.note}) =====')
        folder = out / entry_name(entry).replace('@', '__')
        _retire_if_changed(folder, entry.task, progress)
        try:
            evaluate(entry.task, root, folder, modes=modes, cases=names,
                     kind=entry.dataset, model_config=model_config, allow_upload=allow_upload,
                     random_repeats=random_repeats, progress=progress)
        except Exception as error:
            progress(f'{entry_name(entry)}: FAILED {error}')
    table = collect(out)
    write_tables(out, table)
    return table


def collect(out):
    """One row per task x dataset x target: mean Dice of every mode, selection efficiency."""
    rows = []
    for folder in sorted(Path(out).iterdir()):
        csv_path = folder / 'per_case.csv'
        if not csv_path.is_file() or '__' not in folder.name or '_old_' in folder.name:
            continue
        task, dataset = folder.name.split('__', 1)
        entry = BY_NAME.get(f'{task}@{dataset}')
        with open(csv_path, encoding='utf-8-sig') as handle:
            per_case = [r for r in csv.DictReader(handle) if r.get('status') not in ('failed', 'both_empty') and r['target']]
        for target in sorted({r['target'] for r in per_case}):
            row = dict(task=task, dataset=dataset, target=target, group=entry.group if entry else '',
                       tuned=entry.tuned if entry else '', cases=0)
            for mode in ('random', 'default', 'oracle', 'vlm', 'vlm_blind'):
                values = [0.0 if r['dice'] in ('', 'None') else float(r['dice'])
                          for r in per_case if r['target'] == target and r['mode'] == mode]
                row[mode] = round(float(np.mean(values)), 3) if values else None
                if mode == 'default':
                    row['cases'] = len(values)
            low, high = row['random'], row['oracle']
            row['efficiency_vlm'] = (round((row['vlm'] - low) / (high - low), 2)
                                     if None not in (row['vlm'], low, high) and high - low > 0.02 else None)
            rows.append(row)
    return rows


FIELDS = ('task', 'dataset', 'target', 'group', 'tuned', 'cases', 'random', 'default', 'oracle', 'vlm', 'vlm_blind',
          'efficiency_vlm')


def write_tables(out, rows):
    out = Path(out)
    with open(out / 'suite_summary.csv', 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({k: r.get(k) for k in FIELDS} for r in rows)

    def cell(value):
        return '–' if value is None else f'{value:.3f}' if isinstance(value, float) else str(value)
    lines = ['# Benchmark suite: mean Dice per mode', '',
             'random = random choice checked by the controller (floor, mean of the seeds); default = rules; '
             'oracle = best choice by the reference (ceiling); vlm = model with images; vlm_blind = same model and '
             'table without images. efficiency = (vlm - random) / (oracle - random). A target without a mask counts '
             'as Dice 0. "tuned = False": rules never adjusted on this dataset.', '',
             '| task | dataset | target | n | random | default | oracle | vlm | vlm_blind | efficiency |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['task']} | {r['dataset']}{'' if r['tuned'] in (True, '') else ' *'} | {r['target']} | "
                     f"{r['cases']} | " + ' | '.join(cell(r[m]) for m in ('random', 'default', 'oracle', 'vlm',
                                                                         'vlm_blind', 'efficiency_vlm')) + ' |')
    lines += ['', '\\* rules not tuned on this dataset.', '']
    (out / 'suite_summary.md').write_text('\n'.join(lines), encoding='utf-8')


def compare(outs, path):
    """One table over several suite folders (one per model): rule modes once, vlm / vlm_blind per model."""
    tables = {Path(o).name: {(r['task'], r['dataset'], r['target']): r for r in collect(o)} for o in outs}
    keys = sorted({k for t in tables.values() for k in t})
    names = list(tables)
    head = '| task | dataset | target | random | default | oracle | ' + ' | '.join(
        f'vlm {m} | blind {m}' for m in names) + ' |'
    lines = ['# Benchmark suite: models compared (mean Dice)', '', head,
             '|' + '---|' * (6 + 2 * len(names))]

    def cell(value):
        return '–' if value is None else f'{value:.3f}'
    for key in keys:
        first = next(t[key] for t in tables.values() if key in t)
        row = [*key, cell(first['random']), cell(first['default']), cell(first['oracle'])]
        for m in names:
            r = tables[m].get(key, {})
            row += [cell(r.get('vlm')), cell(r.get('vlm_blind'))]
        lines.append('| ' + ' | '.join(row) + ' |')
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path
