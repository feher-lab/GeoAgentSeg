"""Compare several models on the same random cases and save a detailed report.

    python -m sinus_vlm.benchmark --dataset NasalSeg --configs config\\examples --n 15

Every model JSON in the folder is run through the full pipeline (``evaluate --mode vlm``)
on the SAME randomly drawn cases (fixed seed, so the draw can be repeated) and scored
against the reference labels. Results are written to ``benchmarks/<time>/``:

    benchmark_report.md     the report to read (comparison, per stage, per case, failures)
    benchmark_summary.json  the same numbers for programs
    per_case.csv            one row per model / case / side (final result)
    <model>/                the complete evaluation of each model (masks, logs, summary)

The run can be interrupted and started again with ``--out <same folder>``: finished cases
are not repeated. This sends CT images to each model's provider and costs API usage.
"""
import argparse
import csv
import json
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from .evaluation import SIDES, find_cases

ROOT = Path(__file__).resolve().parents[1]
# OpenAI-style, Anthropic and Gemini usage fields. Output includes hidden reasoning everywhere:
# OpenAI completion_tokens and Anthropic output_tokens already contain it; Gemini reports its
# thinking separately (thoughtsTokenCount, billed as output) next to candidatesTokenCount.
TOKEN_KEYS = {'input_tokens': 'input', 'prompt_tokens': 'input', 'output_tokens': 'output', 'completion_tokens': 'output',
              'promptTokenCount': 'input', 'candidatesTokenCount': 'output', 'thoughtsTokenCount': 'output'}


def reasoning_tokens(usage):
    """Hidden reasoning tokens of one call, whatever the provider calls them."""
    if not isinstance(usage, dict):
        return 0
    details = usage.get('completion_tokens_details') or usage.get('output_tokens_details') or {}
    value = details.get('reasoning_tokens') or details.get('thinking_tokens') or usage.get('thoughtsTokenCount') or 0
    return int(value) if isinstance(value, (int, float)) else 0
FINAL_METRICS = ('dice', 'hd95_mm', 'assd_mm', 'precision', 'recall', 'volume_diff_pct')


def pick_cases(dataset, count, seed):
    cases = sorted(c['case'] for c in find_cases(dataset) if not c['duplicate_of'])
    if count >= len(cases):
        return cases
    return sorted(random.Random(seed).sample(cases, count))


def model_files(folder):
    """(usable, skipped) model JSON files of a folder; keys are checked by code, never shown."""
    from .local_interface import api_file_status
    usable, skipped = [], []
    folder = Path(folder)
    for path in ([folder] if folder.is_file() else sorted(folder.glob('*.json'))):
        info = api_file_status(path, strict=True, check_key=True)
        (usable if info['ready'] else skipped).append(dict(file=path.name, path=str(path.resolve()),
                                                          model=info.get('model'), provider=info.get('provider'),
                                                          reason=None if info['ready'] else info['message']))
    names = [m['model'] for m in usable]
    for m in usable:          # the same model ID in two files (e.g. thinking on/off): label by file
        if names.count(m['model']) > 1:
            m["model"] = Path(m["file"]).stem
    return usable, skipped


def _tokens(value, totals):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in TOKEN_KEYS and isinstance(item, (int, float)):
                totals[TOKEN_KEYS[key]] += int(item)
            else:
                _tokens(item, totals)
    elif isinstance(value, list):
        for item in value:
            _tokens(item, totals)


STAGE_NAMES = {'prepare_case': 'calibrate + candidates', 'input_quality': 'input check', 'maxillary_identifier': 'identification',
               'coarse_segmentation': 'mask', 'lobe_pruning': 'lobe pruning', 'ostium_gate': 'ostium gate',
               'refinement_workflow': 'boundary agents', 'final_anatomy_review': 'review', 'export': 'export'}


def _events(run_dir):
    try:
        return [json.loads(line) for line in (Path(run_dir) / 'logs' / 'events.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    except (OSError, ValueError):
        return []


def timing_of(run_dir):
    """Detailed timing of one pipeline run from its event journal.

    Returns dict(status, started_utc, finished_utc, total_seconds, model_seconds, local_seconds,
    stages=[{stage, seconds, status, calls}], calls=[{call, stage, seconds, status, input, output,
    reasoning, finish_reason, error}]). Every model call is attributed to the stage that was running.
    """
    events = _events(run_dir)
    out = dict(status=None, started_utc=None, finished_utc=None, total_seconds=None, model_seconds=0.0,
               local_seconds=None, stages=[], calls=[])
    if not events:
        return out
    open_stages, started_calls = [], {}
    for event in events:
        name, data = event.get('event'), event.get('data') or {}
        if name == 'run_started':
            out['started_utc'] = event.get('time_utc')
        elif name == 'run_finished':
            out['finished_utc'] = event.get('time_utc'); out['status'] = data.get('status')
        elif name == 'stage_started':
            open_stages.append(data.get('stage'))
            out['stages'].append(dict(stage=data.get('stage'), seconds=None, status='running', calls=0))
        elif name in ('stage_completed', 'stage_failed'):
            stage = data.get('stage')
            row = next((r for r in reversed(out['stages']) if r['stage'] == stage and r['status'] == 'running'), None)
            if row:
                row.update(seconds=round(float(data.get('duration_seconds') or 0), 2),
                           status='completed' if name == 'stage_completed' else 'failed')
            if stage in open_stages:
                open_stages.remove(stage)
        elif name == 'api_call_started':
            started_calls[data.get('call_id')] = open_stages[-1] if open_stages else None
        elif name in ('api_call_completed', 'api_call_failed'):
            call = data.get('call_id')
            meta = data.get('normalized_metadata') or {}
            usage = meta.get('usage') or data.get('usage') or {}
            totals = dict(input=0, output=0)
            _tokens(usage, totals)
            error = data.get('error') or {}
            row = dict(call=call, stage=started_calls.get(call), seconds=round(float(data.get('duration_seconds') or 0), 2),
                       status='completed' if name == 'api_call_completed' else 'failed', input=totals['input'],
                       output=totals['output'], reasoning=reasoning_tokens(usage),
                       finish_reason=meta.get('finish_reason'),
                       error=(f"{error.get('type')}: {str(error.get('message') or '')[:120]}" if error else None))
            out['calls'].append(row)
            out['model_seconds'] += row['seconds']
            stage_row = next((r for r in reversed(out['stages']) if r['stage'] == row['stage']), None)
            if stage_row:
                stage_row['calls'] += 1
        out['total_seconds'] = round(float(event.get('elapsed_seconds') or 0), 1)
    out['model_seconds'] = round(out['model_seconds'], 1)
    if out['total_seconds'] is not None:
        out['local_seconds'] = round(max(0.0, out['total_seconds'] - out['model_seconds']), 1)
    return out


def write_timing(folder, model_name, case_ids):
    """timing_cases.csv and timing_calls.csv inside one model's folder; returns the case rows."""
    folder = Path(folder)
    case_rows, call_rows = [], []
    for case in case_ids:
        case_dir = folder / case
        timing = timing_of(case_dir / 'run')
        retries = sorted(case_dir.glob('run_incomplete_*')) if case_dir.is_dir() else []
        retry_seconds = sum(timing_of(r)['total_seconds'] or 0 for r in retries)
        row = dict(model=model_name, case=case, status=timing['status'] or ('not run' if not (case_dir / 'run').exists() else 'running'),
                   started_utc=timing['started_utc'], finished_utc=timing['finished_utc'], total_seconds=timing['total_seconds'],
                   model_seconds=timing['model_seconds'], local_seconds=timing['local_seconds'],
                   model_calls=len(timing['calls']), failed_calls=sum(c['status'] == 'failed' for c in timing['calls']),
                   input_tokens=sum(c['input'] for c in timing['calls']), output_tokens=sum(c['output'] for c in timing['calls']),
                   reasoning_tokens=sum(c['reasoning'] for c in timing['calls']),
                   slowest_call_seconds=max((c['seconds'] for c in timing['calls']), default=None),
                   earlier_incomplete_attempts=len(retries), earlier_attempts_seconds=round(retry_seconds, 1))
        for stage in STAGE_NAMES:
            matches = [r for r in timing['stages'] if r['stage'] == stage]
            row[f'{stage}_seconds'] = round(sum(r['seconds'] or 0 for r in matches), 2) if matches else None
        case_rows.append(row)
        call_rows += [dict(model=model_name, case=case, **c) for c in timing['calls']]
    for name, rows in (('timing_cases.csv', case_rows), ('timing_calls.csv', call_rows)):
        if rows:
            with (folder / name).open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return case_rows, call_rows


def usage_of(run_dir):
    """API calls, tokens and duration of one pipeline run, from its own logs."""
    out = dict(api_calls=0, failed_calls=0, input=0, output=0, seconds=None)
    try:
        run = json.loads((Path(run_dir) / 'logs' / 'run.json').read_text(encoding='utf-8'))
        out['api_calls'] = int(run.get('api_call_count') or 0)
        out['seconds'] = round(float(run['duration_seconds']), 1) if run.get('duration_seconds') is not None else None
    except (OSError, ValueError, TypeError):
        pass
    try:
        for line in (Path(run_dir) / 'logs' / 'events.jsonl').read_text(encoding='utf-8').splitlines():
            event = json.loads(line)
            name = str(event.get('event') or event.get('type') or '')
            if name == 'api_call_completed':
                _tokens(event, out)
            elif name == 'api_call_failed':
                out['failed_calls'] += 1
    except (OSError, ValueError):
        pass
    return out


def _stat(values, digits=3):
    values = [v for v in values if v is not None]
    if not values:
        return dict(n=0, mean=None, median=None, sd=None, min=None, max=None)
    return dict(n=len(values), mean=round(statistics.fmean(values), digits), median=round(statistics.median(values), digits),
                sd=round(statistics.pstdev(values), digits) if len(values) > 1 else 0.0,
                min=round(min(values), digits), max=round(max(values), digits))


def collect(model, folder, cases=None):
    """Everything known about one model's evaluation folder (optionally only ``cases``)."""
    folder = Path(folder)
    result = dict(model, folder=str(folder), error=None)
    try:
        summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
        rows = list(csv.DictReader((folder / 'per_case.csv').open(encoding='utf-8-sig')))
    except (OSError, ValueError) as error:
        return dict(result, error=f'no results: {type(error).__name__}', rows=[], cases=[], stages={}, final={})
    if cases is not None:
        rows = [r for r in rows if r['case'] in cases]
        summary['cases'] = [c for c in summary.get('cases', []) if c['case'] in cases]
        summary['identification'] = None      # whole-run totals; not valid for a subset
    num = lambda value: float(value) if value not in (None, '', 'None') else None
    for row in rows:
        for key in FINAL_METRICS + ('gt_ml', 'pred_ml'):
            row[key] = num(row.get(key))
        row['small_gt'] = str(row.get('small_gt')).lower() == 'true'
    final = [r for r in rows if r['stage'] == 'final' and r['side'] in SIDES and not r['small_gt']]
    stages = {}
    for stage in dict.fromkeys(r['stage'] for r in rows):
        side_rows = [r for r in rows if r['stage'] == stage and r['side'] in SIDES and not r['small_gt']]
        stages[stage] = _stat([r['dice'] if r['dice'] is not None else 0.0 for r in side_rows])
    cases = []
    for record in summary.get('cases', []):
        use = usage_of(folder / record['case'] / 'run')
        cases.append(dict(case=record['case'], error=record.get('run_error') or record.get('error') or record.get('skipped'),
                          seconds=record.get('seconds'), **{k: use[k] for k in ('api_calls', 'failed_calls', 'input', 'output')}))
    scored = lambda key: [r[key] for r in final if r[key] is not None]
    dice_all = [r['dice'] if r['dice'] is not None else 0.0 for r in final]     # a missed side counts as 0
    identification = summary.get('identification') or {}
    timing_cases, timing_calls = write_timing(folder, model.get('model'), [record['case'] for record in summary.get('cases', [])])
    result.update(timing_cases=timing_cases, timing_calls=timing_calls)
    result.update(rows=rows, cases=cases, stages=stages, final=dict(
        sides=len(final), dice=_stat(dice_all), dice_when_segmented=_stat(scored('dice')),
        hd95_mm=_stat(scored('hd95_mm'), 2), assd_mm=_stat(scored('assd_mm'), 2),
        precision=_stat(scored('precision')), recall=_stat(scored('recall')),
        abs_volume_diff_pct=_stat([abs(v) for v in scored('volume_diff_pct')], 1),
        missed_sides=sum(r['status'] == 'missed' for r in final), dice_below_0_8=sum(d < 0.8 for d in dice_all),
        dice_at_least_0_9=sum(d >= 0.9 for d in dice_all),
        identification={side: f"{v.get('correct')}/{v.get('n')}" for side, v in identification.items()},
        failed_cases=sum(1 for c in cases if c['error']),
        api_calls_per_case=_stat([c['api_calls'] for c in cases if not c['error']], 1),
        seconds_per_case=_stat([c['total_seconds'] for c in timing_cases if c['total_seconds']] or
                               [c['seconds'] for c in cases if c['seconds']], 1),     # pipeline time, also after a resume
        input_tokens=sum(c['input'] for c in cases), output_tokens=sum(c['output'] for c in cases),
        failed_api_calls=sum(c['failed_calls'] for c in cases)))
    return result


def _cell(stat, key='mean', digits=3):
    return '—' if not stat or stat.get(key) is None else f"{stat[key]:.{digits}f}"


def write_report(out, meta, results):
    lines = ['# Model benchmark - maxillary sinus segmentation', '',
             f"- Date: {meta['started']}  ·  dataset: `{meta['dataset']}`  ·  cases: {len(meta['cases'])} ({meta.get('selection') or 'random, seed ' + str(meta['seed'])})",
             f"- Cases: {', '.join(meta['cases'])}",
             '- Every model ran the full pipeline on the same cases; scores are against the reference labels '
             '(left/right maxillary sinus). A side with a reference volume under 1 mL is not scored. '
             'A side the pipeline left empty counts as Dice 0 in "Dice (all sides)".', '']
    if meta.get('sources'):
        if meta.get('left_out'):
            lines += ['**Left out (too few finished cases):** ' + '; '.join(f'{k} ({v})' for k, v in meta['left_out'].items()), '']
        lines += ['**Merged report.** Methods: ' + '; '.join(f'{k} ({v} finished cases)' for k, v in meta['finished_per_method'].items())
                  + '. Every number below is over the cases finished by ALL methods (paired). Non-agent baselines (e.g. nnU-Net, '
                  'scored on its 5-fold cross-validation predictions) have no model calls, so their cost columns are empty.', '']
    if meta.get('skipped'):
        lines += ['**Model files not used:** ' + '; '.join(f"{m['file']} ({m['reason']})" for m in meta['skipped']), '']
    done = {r['model'] for r in results}
    waiting = [m['model'] for m in meta.get('models', []) if m['model'] not in done]
    if waiting:
        lines += [f"**Still running - not finished yet: {', '.join(waiting)}.** This report is rewritten each time a model "
                  'finishes; models that are missing below have not been run yet (they are not errors).', '']
    lines += ['## 1. Comparison (final result)', '',
              '| Model | sides | Dice mean | Dice median | Dice min | Dice ≥0.9 | Dice <0.8 | missed sides | HD95 mm | ASSD mm | precision | recall | abs. volume error % |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        f = r['final']
        if not f:
            lines.append(f"| {r['model']} | — | not run: {r['error']} |||||||||||")
            continue
        lines.append(f"| {r['model']} | {f['sides']} | {_cell(f['dice'])} | {_cell(f['dice'], 'median')} | {_cell(f['dice'], 'min')} | "
                     f"{f['dice_at_least_0_9']} | {f['dice_below_0_8']} | {f['missed_sides']} | {_cell(f['hd95_mm'], digits=2)} | "
                     f"{_cell(f['assd_mm'], digits=2)} | {_cell(f['precision'])} | {_cell(f['recall'])} | {_cell(f['abs_volume_diff_pct'], digits=1)} |")
    lines += ['', '## 2. Reliability and cost', '',
              '| Model | failed cases | identification correct (L / R) | API calls per case | failed API calls | seconds per case | input tokens | output tokens |',
              '|---|---|---|---|---|---|---|---|']
    for r in results:
        f = r['final']
        if f:
            ident = f['identification']
            lines.append(f"| {r['model']} | {f['failed_cases']} | {ident.get('left', '—')} / {ident.get('right', '—')} | "
                         f"{_cell(f['api_calls_per_case'], digits=1)} | {f['failed_api_calls']} | {_cell(f['seconds_per_case'], digits=0)} | "
                         f"{f['input_tokens']:,} | {f['output_tokens']:,} |")
    stage_names = list(dict.fromkeys(s for r in results for s in r.get('stages', {})))
    if stage_names:
        lines += ['', '## 3. Dice after each stage (mean over sides)', '',
                  '`oracle*` stages use the reference labels to pick the candidate (no model): they show what the geometry '
                  'alone allows. The other stages are the model pipeline in order; `final` is the delivered mask.', '',
                  '| Model | ' + ' | '.join(stage_names) + ' |', '|---|' + '---|' * len(stage_names)]
        for r in results:
            if r.get('stages'):
                lines.append(f"| {r['model']} | " + ' | '.join(_cell(r['stages'].get(s)) for s in stage_names) + ' |')
    timed = [r for r in results if r.get('timing_cases')]
    if timed:
        lines += ['', '## 3b. Time per case', '',
                  'Wall time of each pipeline run, split into time waiting for the model and local computation. '
                  '"Reasoning" are the hidden thinking tokens a model reported (DeepSeek thinking mode, o-series, ...).', '',
                  '| Model | cases timed | per case: mean | median | max | model share | calls per case | slowest call s | reasoning tokens per case |',
                  '|---|---|---|---|---|---|---|---|---|']
        for r in timed:
            rows_t = [c for c in r['timing_cases'] if c['total_seconds']]
            totals = [c['total_seconds'] for c in rows_t]
            share = sum(c['model_seconds'] or 0 for c in rows_t) / max(1e-9, sum(totals))
            lines.append(f"| {r['model']} | {len(rows_t)} | {_cell(_stat(totals, 1), digits=0)} s | {_cell(_stat(totals, 1), 'median', 0)} s | "
                         f"{_cell(_stat(totals, 1), 'max', 0)} s | {share:.0%} | {_cell(_stat([c['model_calls'] for c in rows_t], 1), digits=1)} | "
                         f"{_cell(_stat([c['slowest_call_seconds'] for c in rows_t if c['slowest_call_seconds']], 1), 'max', 0)} | "
                         f"{_cell(_stat([c['reasoning_tokens'] for c in rows_t], 0), digits=0)} |")
        stage_keys = [k for k in STAGE_NAMES if any(c.get(f'{k}_seconds') for r in timed for c in r['timing_cases'])]
        lines += ['', 'Mean seconds per stage (model calls included):', '',
                  '| Model | ' + ' | '.join(STAGE_NAMES[k] for k in stage_keys) + ' |', '|---|' + '---|' * len(stage_keys)]
        for r in timed:
            lines.append(f"| {r['model']} | " + ' | '.join(
                _cell(_stat([c[f'{k}_seconds'] for c in r['timing_cases'] if c.get(f'{k}_seconds') is not None], 1), digits=1) for k in stage_keys) + ' |')
        lines += ['', 'Per case (seconds: total / model; calls; reasoning tokens):', '',
                  '| Case | ' + ' | '.join(r['model'] for r in timed) + ' |', '|---|' + '---|' * len(timed)]
        for case in meta['cases']:
            cells = []
            for r in timed:
                c = next((x for x in r['timing_cases'] if x['case'] == case), None)
                if not c or not c['total_seconds']:
                    cells.append(c['status'] if c else '—'); continue
                extra = f", {c['earlier_incomplete_attempts']} earlier attempt(s)" if c['earlier_incomplete_attempts'] else ''
                cells.append(f"{c['total_seconds']:.0f} / {c['model_seconds']:.0f}; {c['model_calls']}; {c['reasoning_tokens']:,}"
                             + (' ⚠' if c['status'] not in ('completed', 'completed_with_warnings', 'abstained') else '') + extra)
            lines.append(f'| {case} | ' + ' | '.join(cells) + ' |')
        lines += ['', 'Every model call (stage, seconds, tokens, finish reason, error) is listed in `timing_calls.csv`; '
                  'per-case totals and per-stage seconds in `timing_cases.csv` (both here and in each model folder).']
    lines += ['', '## 4. Per case (final Dice, left / right)', '',
              '| Case | ' + ' | '.join(r['model'] for r in results) + ' |', '|---|' + '---|' * len(results)]
    for case in meta['cases']:
        cells = []
        for r in results:
            by_side = {row['side']: row for row in r.get('rows', []) if row['case'] == case and row['stage'] == 'final'}
            def show(side):
                row = by_side.get(side)
                if row is None:
                    return 'n/a'
                if row['small_gt']:
                    return '(ref <1 mL)'
                return 'missed' if row['dice'] is None else f"{row['dice']:.3f}"
            error = next((c['error'] for c in r.get('cases', []) if c['case'] == case and c['error']), None)
            cells.append(f"{show('left')} / {show('right')}" + (' ⚠' if error else ''))
        lines.append(f'| {case} | ' + ' | '.join(cells) + ' |')
    problems = [(r['model'], c['case'], c['error']) for r in results for c in r.get('cases', []) if c['error']]
    if problems:
        lines += ['', '## 5. Errors', ''] + [f'- **{m}** · {c}: {str(e)[:300]}' for m, c, e in problems]
    lines += ['', '_Reading the per-case table: a number is the Dice of the delivered mask; `0.000` means a mask was produced but '
              'on the wrong structure; `missed` means that side was left empty; `(ref <1 mL)` is not scored; ⚠ marks a case '
              'whose run reported an error (see Errors)._']
    lines += ['', '## Notes', '',
              f"- {len(meta['cases'])} cases is a small sample: differences of a few thousandths of Dice between models are not meaningful.",
              '- Reference labels follow the NasalSeg annotation convention; they are not a clinical gold standard.',
              '- Token counts are what the providers reported in the responses that were logged; a provider that reports nothing shows 0.',
              '- Complete per-model results (masks, every model request and answer with keys removed) are in the model folders.']
    (out / 'benchmark_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    for name, key in (('timing_cases.csv', 'timing_cases'), ('timing_calls.csv', 'timing_calls')):
        rows_t = [row for r in results for row in r.get(key) or []]
        if rows_t:
            fields_t = list(dict.fromkeys(k for row in rows_t for k in row))
            with (out / name).open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields_t); writer.writeheader(); writer.writerows(rows_t)
    compact = [dict({k: v for k, v in r.items() if k not in ('rows', 'path', 'timing_calls')}) for r in results]
    (out / 'benchmark_summary.json').write_text(json.dumps(dict(meta, models=compact), ensure_ascii=False, indent=2, default=str),
                                                 encoding='utf-8')
    fields = ['model', 'case', 'side', 'status', 'gt_ml', 'pred_ml', *FINAL_METRICS]
    with (out / 'per_case.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for r in results:
            for row in r.get('rows', []):
                if row['stage'] == 'final' and row['side'] in SIDES:
                    writer.writerow(dict(row, model=r['model']))


def _evaluate_model(dataset, folder, cases, config_path, label):
    """One model's evaluation; runs in its own process when models run in parallel."""
    from .evaluate import run_evaluation

    def progress(message):
        print(f'[{label}] {message}', flush=True)
    try:
        run_evaluation(dataset, Path(folder), mode='vlm', cases=cases, config_file=config_path, allow_upload=True,
                       progress=progress)
        return None
    except Exception as error:      # one model failing must not lose the others
        text = f'{type(error).__name__}: {error}'
        progress('stopped: ' + text[:300])
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / 'benchmark_error.txt').write_text(text, encoding='utf-8')
        return text


def run(dataset, configs, out, *, count=15, seed=20261110, cases=None, first=None, only=None, parallel=1,
        executor_factory=None, progress=print):
    from . import oplog
    from .evaluate import run_evaluation
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan_file = out / 'benchmark_plan.json'
    if plan_file.exists():          # resuming: keep the same cases
        meta = json.loads(plan_file.read_text(encoding='utf-8'))
    else:
        meta = dict(started=datetime.now().isoformat(timespec='seconds'), dataset=str(Path(dataset).resolve()), seed=seed,
                    cases=cases or pick_cases(dataset, count, seed))
        if not cases and count >= 10 ** 9:
            meta['selection'] = 'all cases of the dataset'
    usable, skipped = model_files(configs)
    if only:       # selected models run in the order they were given
        order = {name: i for i, name in enumerate(only)}
        usable.sort(key=lambda m: order.get(Path(m['file']).stem, len(order)))
    if first:      # run this model before the others (e.g. --first deepseek)
        usable.sort(key=lambda m: (first.lower() not in (m['file'] + ' ' + str(m['model'])).lower(),
                                   'thinking' in m['file'].lower()))     # the fast variant before the thinking one
    meta.update(configs=str(Path(configs).resolve()), skipped=skipped,
                models=[dict(file=m['file'], model=m['model'], provider=m['provider']) for m in usable])
    plan_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    if not usable:
        raise ValueError('No usable model JSON in ' + str(configs) + ': ' + '; '.join(f"{m['file']}: {m['reason']}" for m in skipped))
    progress(f"Cases ({len(meta['cases'])}): {', '.join(meta['cases'])}")
    progress('Models: ' + ', '.join(f"{m['model']} ({m['file']})" for m in usable))
    for m in skipped:
        progress(f"Skipped {m['file']}: {m['reason']}")
    oplog.log('benchmark_started', models=[m['model'] for m in usable], cases=meta['cases'], folder=str(out))
    results = []
    selected = [m for m in usable if not only or Path(m['file']).stem in only]
    for model in usable:            # not selected: report what is already there
        folder = out / Path(model['file']).stem
        if model not in selected and folder.exists():
            result = collect(model, folder); result['wall_seconds'] = 0.0; results.append(result)
    if results:
        write_report(out, meta, results)
    if parallel > 1 and len(selected) > 1:
        # Several models at the same time, each in its own process (the model calls are
        # the slow part). Only this process writes the report, after each model finishes.
        from concurrent.futures import ProcessPoolExecutor, as_completed
        factory = executor_factory or ProcessPoolExecutor
        workers = min(parallel, len(selected))
        progress(f"Running {len(selected)} models, {workers} at the same time: " + ', '.join(m['model'] for m in selected))
        started = {Path(m['file']).stem: time.perf_counter() for m in selected}
        with factory(max_workers=workers) as pool:
            jobs = {pool.submit(_evaluate_model, str(dataset), str(out / Path(m['file']).stem), meta['cases'], m['path'],
                                Path(m['file']).stem): m for m in selected}
            for job in as_completed(jobs):
                model = jobs[job]
                stem = Path(model['file']).stem
                try:
                    job.result()
                except Exception as error:      # the worker process itself died
                    progress(f"{model['model']} stopped: {type(error).__name__}: {str(error)[:300]}")
                result = collect(model, out / stem)
                result['wall_seconds'] = round(time.perf_counter() - started[stem], 1)
                results.append(result)
                order = {Path(m['file']).stem: i for i, m in enumerate(usable)}
                results.sort(key=lambda r: order.get(Path(r['file']).stem, len(order)))
                write_report(out, meta, results)
                progress(f"=== finished: {model['model']} ===")
    else:
        for index, model in enumerate(selected, 1):
            folder = out / Path(model['file']).stem
            progress(f"\n=== [{index}/{len(selected)}] {model['model']} ===")
            started = time.perf_counter()
            try:
                run_evaluation(dataset, folder, mode='vlm', cases=meta['cases'], config_file=model['path'], allow_upload=True,
                               progress=progress)
            except Exception as error:      # one model failing must not lose the others
                progress(f"{model['model']} stopped: {type(error).__name__}: {str(error)[:300]}")
                folder.mkdir(parents=True, exist_ok=True)
                (folder / 'benchmark_error.txt').write_text(f'{type(error).__name__}: {error}', encoding='utf-8')
            result = collect(model, folder)
            result['wall_seconds'] = round(time.perf_counter() - started, 1)
            results.append(result)
            write_report(out, meta, results)        # the report is usable after every model
    oplog.log('benchmark_finished', folder=str(out), models={r['model']: (r['final'] or {}).get('dice', {}).get('mean') for r in results})
    progress(f"\nReport: {out / 'benchmark_report.md'}")
    return results


def rebuild_report(out, progress=print):
    """Rewrite the report and CSVs of a benchmark folder from its saved results. Runs no model."""
    out = Path(out).resolve()
    meta = json.loads((out / 'benchmark_plan.json').read_text(encoding='utf-8'))
    results = []
    for model in meta.get('models', []):
        folder = out / Path(model['file']).stem
        if folder.exists():
            result = collect(model, folder)
            result['wall_seconds'] = 0.0
            results.append(result)
    if not results:
        raise ValueError(f'No model results in {out}.')
    write_report(out, meta, results)
    progress(f"Report rebuilt ({len(results)} models): {out / 'benchmark_report.md'}")
    return results


def _methods(folder):
    """(name, folder) of every scored method in a benchmark, nnU-Net or evaluation folder."""
    folder = Path(folder)
    if (folder / 'summary.json').exists() and (folder / 'per_case.csv').exists():
        try:
            name = json.loads((folder / 'method.json').read_text(encoding='utf-8'))['method']
        except (OSError, ValueError, KeyError):
            name = folder.name
        return [(name, folder)]
    names = {}
    try:
        plan = json.loads((folder / 'benchmark_plan.json').read_text(encoding='utf-8'))
        names = {Path(m['file']).stem: m['model'] for m in plan.get('models', [])}
    except (OSError, ValueError, KeyError):
        pass
    found = []
    for sub in sorted(folder.iterdir()):
        if sub.is_dir() and (sub / 'summary.json').exists() and (sub / 'per_case.csv').exists():
            name = names.get(sub.name, sub.name)
            try:
                name = json.loads((sub / 'method.json').read_text(encoding='utf-8'))['method']
            except (OSError, ValueError, KeyError):
                pass
            found.append((name, sub))
    return found


def _finished(folder):
    """Cases with a scored final result (a run that stopped with an error does not count)."""
    try:
        rows = list(csv.DictReader((Path(folder) / 'per_case.csv').open(encoding='utf-8-sig')))
        summary = json.loads((Path(folder) / 'summary.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return set()
    failed = {c['case'] for c in summary.get('cases', []) if c.get('run_error') or c.get('error') or c.get('skipped')}
    return {r['case'] for r in rows if r['stage'] == 'final'} - failed


def merge(folders, out, progress=print, min_cases=20):
    """One paired report over several finished benchmarks (cloud models, local models, nnU-Net, ...).

    Only the cases that EVERY method finished are compared, so all numbers are paired. A method
    with fewer than ``min_cases`` finished cases (e.g. a model stopped by its provider's quota) is
    left out of the comparison and listed, so it cannot shrink the paired set to a handful of cases.
    """
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        if not Path(folder).is_dir():
            progress(f'not found, left out: {folder}')
    folders = [f for f in folders if Path(f).is_dir()]
    methods = [m for folder in folders for m in _methods(folder)]
    if not methods:
        raise ValueError('No scored results in: ' + ', '.join(map(str, folders)))
    done = {name: _finished(path) for name, path in methods}
    left_out = {name: len(cases) for name, cases in done.items() if len(cases) < min_cases}
    for name, count in left_out.items():
        progress(f'left out of the paired comparison: {name} ({count} finished cases < {min_cases})')
    methods = [(name, path) for name, path in methods if name not in left_out]
    done = {name: cases for name, cases in done.items() if name not in left_out}
    if not done:
        raise ValueError(f'No method finished at least {min_cases} cases.')
    common = set.intersection(*done.values())
    for name, cases in done.items():
        progress(f'{name}: {len(cases)} finished cases')
    progress(f'compared on the {len(common)} cases finished by every method')
    if not common:
        raise ValueError('No case was finished by every method yet.')
    dataset = None
    for folder in folders:
        for plan_name in ('benchmark_plan.json', 'evaluation_plan.json'):
            try:
                dataset = dataset or json.loads((Path(folder) / plan_name).read_text(encoding='utf-8')).get('dataset')
            except (OSError, ValueError):
                pass
    meta = dict(started=datetime.now().isoformat(timespec='seconds'), dataset=dataset or '?', seed=None,
                cases=sorted(common), selection='paired: the cases finished by every method', left_out=left_out,
                sources=[str(Path(f).resolve()) for f in folders],
                finished_per_method={name: len(cases) for name, cases in done.items()},
                models=[dict(file=path.name, model=name, provider=None) for name, path in methods])
    results = [collect(dict(file=path.name, model=name, provider=None, path=str(path)), path, cases=common)
               for name, path in methods]
    write_report(out, meta, results)
    progress(f"Report: {out / 'benchmark_report.md'}")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run several model JSONs on the same random cases and report.')
    parser.add_argument('--dataset', default=str(ROOT / 'NasalSeg'))
    parser.add_argument('--configs', help='Folder with the model JSON files (default: config/examples, else models)')
    parser.add_argument('--n', type=int, default=15, help='Number of random cases')
    parser.add_argument('--all', action='store_true', help='Every case of the dataset (full run)')
    parser.add_argument('--config', help='One model JSON instead of a folder')
    parser.add_argument('--parallel', type=int, default=1, help='Run this many models at the same time (separate processes)')
    parser.add_argument('--first', help='Run the model whose file or name contains this text first')
    parser.add_argument('--only', help='Comma-separated model file names (without .json) to run; the others are only reported. '
                        'With an existing --out this repeats exactly the cases that did not finish.')
    parser.add_argument('--seed', type=int, default=20261110)
    parser.add_argument('--cases', help='Comma-separated case IDs instead of a random draw')
    parser.add_argument('--out', help='Output folder (default: benchmarks/<time>); give an existing one to resume')
    parser.add_argument('--min-cases', type=int, default=20, help='--merge: leave out methods with fewer finished cases')
    parser.add_argument('--merge', nargs='+', metavar='FOLDER',
                        help='Do not run anything: one paired report over finished benchmark / nnU-Net folders')
    parser.add_argument('--report', nargs='+', metavar='FOLDER',
                        help='Do not run anything: rewrite the report of finished benchmark folders from their results')
    args = parser.parse_args(argv)
    if args.report:
        try:
            for folder in args.report:
                rebuild_report(folder)
        except (OSError, ValueError, KeyError) as error:
            print('Report failed: ' + str(error), file=sys.stderr)
            return 1
        return 0
    if args.merge:
        try:
            merge(args.merge, args.out or ROOT / 'benchmarks' / 'paper_comparison', min_cases=args.min_cases)
        except (OSError, ValueError) as error:
            print('Merge failed: ' + str(error), file=sys.stderr)
            return 1
        return 0
    configs = args.config or args.configs or next((str(p) for p in (ROOT / 'config' / 'examples', ROOT / 'models') if any(p.glob('*.json'))), None)
    if not configs:
        parser.error('No folder with model JSON files found; pass --configs.')
    out = args.out or ROOT / 'benchmarks' / datetime.now().strftime('%Y%m%d_%H%M%S')
    try:
        run(args.dataset, configs, out, count=10 ** 9 if args.all else args.n, seed=args.seed,
            cases=[c.strip() for c in args.cases.split(',')] if args.cases else None, first=args.first,
            only=[x.strip().removesuffix('.json') for x in args.only.split(',') if x.strip()] if args.only else None,
            parallel=max(1, args.parallel))
    except (OSError, ValueError) as error:
        print('Benchmark failed: ' + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
