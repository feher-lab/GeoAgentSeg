"""Dataset accuracy evaluation against ground-truth maxillary sinus labels.

    python -m sinus_vlm.evaluate --dataset ..\\NasalSeg --mode oracle
    python -m sinus_vlm.evaluate --dataset ..\\NasalSeg --mode vlm --profile NAME --cases P001,P004 --allow-upload

Modes
-----
oracle    No API. Candidates are generated exactly as in a real run, then the
          ground truth picks the best candidate per side. This is the ceiling
          of the local candidate + mask algorithm if identification were perfect;
          it does not include the refinement agents.
vlm       Full commercial pipeline per case (paid; every case = all agent calls),
          then every stage mask is scored: coarse (identifier), each refinement
          stage, and the final reviewed mask. The oracle is computed alongside
          (free) so identification errors and algorithm limits can be separated.
existing  Re-score case folders already in --out without running anything.

Outputs in --out: per_case.csv (case x stage x side), summary.json, summary.md,
and one folder per case. Results are written after every case.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from .evaluation import (SIDES, evaluate_mask, evaluate_mask_file, find_cases, load_ground_truth,
                         summarize)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGES = ('oracle_coarse', 'oracle', 'oracle_multi', 'unpruned', 'pruned', 'gated', 'coarse', 'boundary', 'coordinated', 'final')
STAGE_FILES = {'unpruned': 'agent_refinement/lobe_pruning/unpruned_mask.nii.gz',
               'pruned': 'agent_refinement/ostium_gate/ungated_mask.nii.gz',
               'gated': 'agent_refinement/ostium_gate/gated_mask.nii.gz',
               'coarse': 'agent_refinement/coarse_mask.nii.gz',
               'boundary': 'agent_refinement/boundary_mask.nii.gz',
               'coordinated': 'agent_refinement/coordinated_mask.nii.gz',
               'final': 'maxillary_mask.nii.gz'}
STAGE_LABELS = {'oracle_coarse': '理想识别上限 · 小叶修剪前',
                'oracle': '理想识别上限（真值选候选，无 API；含工具默认的小叶修剪）',
                'unpruned': 'VLM 识别后、小叶修剪前',
                'pruned': '小叶修剪后、窦口分界前',
                'gated': '窦口分界后',
                'oracle_multi': '假设上限：每侧允许选多个候选碎片（当前流程不支持）',
                'coarse': 'VLM 识别 + 小叶修剪后（优化 agent 的固定 anchor）',
                'boundary': '局部边界优化后', 'coordinated': '连续切片统筹后',
                'final': '最终输出（复核通过）'}
METRICS = ('dice', 'iou', 'precision', 'recall', 'hd95_mm', 'assd_mm', 'volume_diff_ml', 'volume_diff_pct')


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str),
                          encoding='utf-8')


def oracle_case(ct, label, out, *, labels='1,2', threshold=-300, opening_mm=3.0, intensity_offset=0,
                keep_views=False, candidate_method='watershed'):
    """Best achievable result of the local algorithm given perfect identification."""
    from .core import native_array, save_native_mask, segment
    from .domain import RunOptions
    from .engine import prepare_case

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gt = load_ground_truth(label, ct, labels=labels, threshold=threshold, intensity_offset=intensity_offset)
    options = RunOptions(ct=ct, output=out, mode='prepare', threshold=threshold, opening_mm=opening_mm,
                         intensity_offset=intensity_offset, candidate_method=candidate_method)
    try:
        case = prepare_case(options)
    except ValueError as error:  # no air candidates at all
        empty = np.zeros(gt.masks['left'].shape, dtype=np.uint8)
        result = dict(selections=[], diagnostics={}, error=str(error), metrics=evaluate_mask(empty, gt))
        _json(out / 'oracle.json', result)
        return result
    volume, components = case.volume, case.components
    ornt = nib.orientations.io_orientation(volume.original.affine)
    stride = tuple(int(s) for s in volume.stride)
    candidate_ids = [c['id'] for c in case.candidates]
    accepted = np.isin(components, candidate_ids)
    any_component = components > 0
    scores, diagnostics, fragments = {}, {}, {}
    for side in SIDES:
        canonical = nib.orientations.apply_orientation(gt.masks[side], ornt).astype(bool)
        small = canonical[::stride[0], ::stride[1], ::stride[2]]
        n_gt = int(small.sum())
        scores[side], fragments[side] = {}, []
        for ident in candidate_ids:
            comp = components == ident
            size = int(comp.sum())
            inter = int(np.count_nonzero(comp & small))
            if inter:
                scores[side][ident] = 2 * inter / (size + n_gt)
            if size and inter / size >= 0.5:  # mostly inside this GT sinus: a fragment of it
                fragments[side].append(ident)
        diagnostics[side] = dict(
            gt_covered_by_candidates=round(float((small & accepted).sum() / n_gt), 4) if n_gt else None,
            gt_covered_by_any_air_component=round(float((small & any_component).sum() / n_gt), 4) if n_gt else None,
            best_candidate_dice_coarse_grid=round(max(scores[side].values()), 4) if scores[side] else 0.0,
            overlapping_candidates=len(scores[side]))
    # Assign at most one candidate per side, never the same candidate twice.
    pairs = sorted(((score, side, ident) for side in SIDES for ident, score in scores[side].items()), reverse=True)
    chosen, used = {}, set()
    for score, side, ident in pairs:
        if side not in chosen and ident not in used:
            chosen[side] = ident
            used.add(ident)
    selections = [dict(side=side, candidate_id=chosen[side]) for side in SIDES if side in chosen]
    mask = segment(volume, components, case.candidates, selections, threshold) if selections else \
        np.zeros(volume.data.shape, dtype=np.uint8)
    coarse_metrics = evaluate_mask(native_array(volume, mask), gt)
    lobe_audit = None
    if selections and candidate_method == 'watershed':
        from .lobes import apply_lobe_plan, plan_lobes
        mask, lobe_audit = apply_lobe_plan(mask, plan_lobes(volume, mask))  # tool defaults, no agent
    native = save_native_mask(volume, mask, out / 'oracle_mask.nii.gz')
    metrics = evaluate_mask(native, gt)
    # What-if ceiling: the identifier may pick every fragment of a split sinus.
    multi = [dict(side=side, candidate_id=ident) for side in SIDES for ident in fragments[side]]
    multi_mask = segment(volume, components, case.candidates, multi, threshold) if multi else \
        np.zeros(volume.data.shape, dtype=np.uint8)
    multi_native = native_array(volume, multi_mask)
    for side in SIDES:
        diagnostics[side]['fragments'] = len(fragments[side])
    result = dict(selections=selections, candidate_count=len(case.candidates), diagnostics=diagnostics,
                  metrics=metrics, coarse_metrics=coarse_metrics, lobe_pruning=lobe_audit,
                  multi_selections=multi, multi_metrics=evaluate_mask(multi_native, gt))
    _json(out / 'oracle.json', result)
    if not keep_views:
        for path in (out / 'candidate_views').glob('*.png'):
            path.unlink()
    return result


def score_run_dir(run_dir, gt):
    """Score every stage mask in one pipeline output folder against loaded GT."""
    run_dir = Path(run_dir)
    stages = {}
    for stage, relative in STAGE_FILES.items():
        path = run_dir / relative
        if path.exists():
            stages[stage] = evaluate_mask_file(path, gt)
    status = _read_status(run_dir)
    if 'final' not in stages and status in ('failed', 'abstained', 'completed') and stages:
        # Identification ran but nothing was approved: the delivered output is empty.
        stages['final'] = evaluate_mask(np.zeros(gt.masks['left'].shape, dtype=np.uint8), gt)
        stages['final']['no_output_reason'] = status
    return stages


def score_case_dir(case_dir, ct, label, *, labels='1,2', threshold=-300, intensity_offset=0):
    """Score the oracle and every stage mask that exists in a case folder."""
    case_dir = Path(case_dir)
    gt = load_ground_truth(label, ct, labels=labels, threshold=threshold, intensity_offset=intensity_offset)
    stages = {}
    oracle = case_dir / 'oracle' / 'oracle.json'
    if oracle.exists():
        record = json.loads(oracle.read_text(encoding='utf-8'))
        stages['oracle'] = record['metrics']
        if record.get('coarse_metrics') and record.get('lobe_pruning') is not None:
            stages['oracle_coarse'] = record['coarse_metrics']
        if record.get('multi_metrics'):
            stages['oracle_multi'] = record['multi_metrics']
    if (case_dir / 'run').is_dir():
        stages.update(score_run_dir(case_dir / 'run', gt))
    return stages, gt


def _read_status(run_dir):
    try:
        return json.loads((Path(run_dir) / 'status.json').read_text(encoding='utf-8')).get('status')
    except (OSError, ValueError):
        return None


def _identification(case_dir):
    """Did the VLM identifier pick the oracle's candidate for each side?

    Uses the identifier's own validated selection (first ``selection_validated``
    event), before refinement or the review gate could remove a side.
    """
    case_dir = Path(case_dir)
    try:
        oracle = json.loads((case_dir / 'oracle' / 'oracle.json').read_text(encoding='utf-8'))
        events = json.loads((case_dir / 'run' / 'logs' / 'events.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    picked = None
    for event in events:
        if isinstance(event, dict) and event.get('event') == 'selection_validated':
            try:
                picked = {item['side']: item['candidate_id'] for item in event['data']['selections']}
            except (KeyError, TypeError):
                picked = None
            break
    if picked is None:
        return None
    truth = {item['side']: item['candidate_id'] for item in oracle.get('selections', [])}
    return {side: dict(oracle=truth.get(side), vlm=picked.get(side),
                       correct=(picked.get(side) == truth[side]) if side in truth else None)
            for side in SIDES}


def _rows(case, stages):
    rows = []
    for stage, metrics in stages.items():
        for side in SIDES + ('union',):
            values = metrics['union'] if side == 'union' else metrics['sides'][side]
            rows.append(dict(case=case, stage=stage, side=side, **{k: values.get(k) for k in
                ('status', 'gt_ml', 'pred_ml', 'small_gt') + METRICS},
                laterality_swapped=metrics.get('laterality_swapped')))
    return rows


def build_summary(meta, rows, cases, identification):
    summary = dict(meta, generated_utc=datetime.now(timezone.utc).isoformat(), stages={})
    for stage in STAGES:
        stage_rows = [r for r in rows if r['stage'] == stage]
        if not stage_rows:
            continue
        block = dict(label=STAGE_LABELS[stage], cases=len({r['case'] for r in stage_rows}), sides={})
        for side in SIDES + ('union',):
            side_rows = [r for r in stage_rows if r['side'] == side]
            evaluable = [r for r in side_rows if not r['small_gt']]
            block['sides'][side] = dict(
                evaluable=len(evaluable), small_gt_excluded=len(side_rows) - len(evaluable),
                status_counts={s: sum(r['status'] == s for r in evaluable)
                               for s in ('ok', 'missed', 'false_positive', 'both_empty')},
                **{metric: summarize(evaluable, key=metric) for metric in METRICS})
        block['laterality_swaps'] = sum(1 for r in stage_rows if r['side'] == 'left' and r['laterality_swapped'])
        summary['stages'][stage] = block
    if identification:
        per_side = {}
        for side in SIDES:
            values = [v[side] for v in identification.values() if v and v[side]['oracle'] is not None]
            per_side[side] = dict(n=len(values), correct=sum(bool(v['correct']) for v in values),
                                  abstained=sum(v['vlm'] is None for v in values))
        summary['identification'] = per_side
    diag = [c.get('diagnostics', {}) for c in cases if c.get('diagnostics')]
    if diag:
        summary['candidate_generation'] = {side: dict(
            gt_not_in_any_candidate=sum(1 for d in diag if d.get(side) and not d[side]['overlapping_candidates']),
            gt_coverage_by_candidates=summarize([d[side] for d in diag if d.get(side)], key='gt_covered_by_candidates'),
            gt_coverage_by_any_air_component=summarize([d[side] for d in diag if d.get(side)],
                                                       key='gt_covered_by_any_air_component'))
            for side in SIDES}
    return summary


def _fmt(stat, digits=3):
    if not stat or not stat.get('n'):
        return '—'
    return f"{stat['mean']:.{digits}f} ± {stat['sd']:.{digits}f}（中位 {stat['median']:.{digits}f}）"


def write_markdown(path, summary, rows):
    side_names = {'left': '患者左', 'right': '患者右', 'union': '双侧合并'}
    lines = [f"# 上颌窦分割精度评估（{summary['mode']}）", '',
             f"数据集：`{summary['dataset']}`；评估 {summary['evaluated_cases']} 例"
             f"（跳过重复扫描 {len(summary.get('duplicates_skipped', []))} 例）。",
             f"参数：候选方法 {summary['parameters'].get('candidate_method', 'opening')}，阈值 {summary['parameters']['threshold']}，开运算 {summary['parameters']['opening_mm']} mm（仅旧方法使用），"
             f"强度偏移 {summary['parameters']['intensity_offset']}。真值标签：{summary['labels']}（按物理位置判定患者左右）。",
             f"真值某侧 < 1 mL 的不计入均值（单独计数）。Dice/IoU 越高越好，HD95/ASSD（mm）越低越好。", '']
    for stage, block in summary['stages'].items():
        lines += [f"## {block['label']}", '',
                  '| 侧别 | 可评估 | Dice | IoU | HD95 (mm) | ASSD (mm) | 体积差 (mL) | 漏检 | 误检 |',
                  '|---|---|---|---|---|---|---|---|---|']
        for side, data in block['sides'].items():
            lines.append(f"| {side_names[side]} | {data['evaluable']} | {_fmt(data['dice'])} | {_fmt(data['iou'])} | "
                         f"{_fmt(data['hd95_mm'], 2)} | {_fmt(data['assd_mm'], 2)} | {_fmt(data['volume_diff_ml'], 2)} | "
                         f"{data['status_counts']['missed']} | {data['status_counts']['false_positive']} |")
        if block['laterality_swaps']:
            lines.append(f"\n左右疑似互换：{block['laterality_swaps']} 例。")
        lines.append('')
    if summary.get('identification'):
        lines += ['## VLM 识别是否选中与真值最匹配的候选', '']
        for side, data in summary['identification'].items():
            lines.append(f"- {side_names[side]}：{data['correct']}/{data['n']} 正确，拒绝选择 {data['abstained']}")
        lines.append('')
    if summary.get('candidate_generation'):
        lines += ['## 候选生成诊断（与 VLM 无关）', '']
        for side, data in summary['candidate_generation'].items():
            lines.append(f"- {side_names[side]}：没有任何候选与真值重叠 {data['gt_not_in_any_candidate']} 例；"
                         f"候选对真值的平均覆盖 {_fmt(data['gt_coverage_by_candidates'])}；"
                         f"若不过滤候选，含气连通域覆盖 {_fmt(data['gt_coverage_by_any_air_component'])}")
        lines.append('')
    worst = sorted((r for r in rows if r['side'] in SIDES and r['dice'] is not None and not r['small_gt']
                    and r['stage'] == ('final' if 'final' in summary['stages'] else 'oracle')),
                   key=lambda r: r['dice'])[:10]
    if worst:
        lines += ['## Dice 最低的 10 个侧别', '', '| 病例 | 侧别 | Dice | 状态 | 真值 mL | 预测 mL |', '|---|---|---|---|---|---|']
        lines += [f"| {r['case']} | {side_names[r['side']]} | {r['dice']:.3f} | {r['status']} | {r['gt_ml']} | {r['pred_ml']} |"
                  for r in worst]
    lines += ['', '注：精度只针对上颌窦含气腔，与真值标注的定义一致程度会影响上限；没有对真值本身做人工复核。']
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_outputs(out, meta, rows, case_records, identification):
    fields = ['case', 'stage', 'side', 'status', 'gt_ml', 'pred_ml', 'small_gt', *METRICS, 'laterality_swapped']
    with (out / 'per_case.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = build_summary(meta, rows, case_records, identification)
    summary['cases'] = case_records
    _json(out / 'summary.json', summary)
    write_markdown(out / 'summary.md', summary, rows)
    return summary


def run_evaluation(dataset, out, *, mode='oracle', cases=None, limit=None, labels='1,2', threshold=-300,
                   opening_mm=3.0, intensity_offset=0, dedupe=True, keep_views=False, config_file=None,
                   api_config=None, workflow_file=None, role_models=None, allow_upload=False,
                   candidate_method='watershed',
                   progress=print):
    if mode not in ('oracle', 'vlm', 'existing'):
        raise ValueError('mode 必须是 oracle、vlm 或 existing。')
    if mode == 'vlm' and not allow_upload:
        raise ValueError('vlm 模式会把 CT 图像发送到所选 API，并按病例产生费用；请显式传入 --allow-upload。')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    found = find_cases(dataset, dedupe=dedupe)
    duplicates = [dict(case=c['case'], duplicate_of=c['duplicate_of']) for c in found if c['duplicate_of']]
    selected = [c for c in found if not c['duplicate_of']]
    if cases:
        wanted = set(cases)
        selected = [c for c in found if c['case'] in wanted]
        missing = wanted - {c['case'] for c in selected}
        if missing:
            raise ValueError('找不到病例：' + '、'.join(sorted(missing)))
    if limit:
        selected = selected[:limit]
    models = None
    if mode == 'vlm':
        from .model_plan import resolve_models
        from .workflow import load_workflow
        models = resolve_models(load_workflow(workflow_file), default_config=api_config, config_file=config_file,
                                overrides=role_models)
    meta = dict(mode=mode, dataset=str(Path(dataset).resolve()), labels=labels, evaluated_cases=len(selected),
                duplicates_skipped=duplicates,
                parameters=dict(threshold=threshold, opening_mm=opening_mm, intensity_offset=intensity_offset,
                                candidate_method=candidate_method),
                models=models.summary() if models else None,
                expected_api_calls=(models.expected_api_calls * len(selected)) if models else 0)
    _json(out / 'evaluation_plan.json', dict(meta, cases=[c['case'] for c in selected]))
    if progress and mode == 'vlm':
        progress(f"计划：{len(selected)} 例，每例 {models.expected_api_calls} 次 API 调用，共约 "
                 f"{meta['expected_api_calls']} 次（拒绝或失败时会更少）。")
    rows, records, identification, stop = [], [], {}, None
    for index, item in enumerate(selected, 1):
        case, case_dir = item['case'], out / item['case']
        record = dict(case=case, image=str(item['image']), label=str(item['label']))
        started = time.perf_counter()
        try:
            if stop:
                record['skipped'] = stop
            else:
                if mode in ('oracle', 'vlm'):
                    oracle = oracle_case(item['image'], item['label'], case_dir / 'oracle', labels=labels,
                                         threshold=threshold, opening_mm=opening_mm,
                                         intensity_offset=intensity_offset, keep_views=keep_views,
                                         candidate_method=candidate_method)
                    record['diagnostics'] = oracle.get('diagnostics')
                    record['oracle_selections'] = oracle.get('selections')
                previous = case_dir / 'run'
                if mode == 'vlm' and previous.exists() and _read_status(previous) not in ('completed', 'completed_with_warnings', 'abstained'):
                    # An interrupted or failed run is repeated on resume; the old folder is kept beside it.
                    number = 1
                    while (case_dir / f'run_incomplete_{number}').exists():
                        number += 1
                    previous.rename(case_dir / f'run_incomplete_{number}')
                if mode == 'vlm' and not (case_dir / 'run').exists():
                    from . import pipeline
                    from .batch import _terminal_http
                    try:
                        pipeline.run(item['image'], case_dir / 'run', mode='vlm', threshold=threshold,
                                     opening_mm=opening_mm, allow_upload=True, intensity_offset=intensity_offset,
                                     config_file=config_file, api_config=api_config, workflow_file=workflow_file,
                                     role_models=role_models, candidate_method=candidate_method)
                    except Exception as error:  # scored below as "no output"; stop on account errors
                        record['run_error'] = f'{type(error).__name__}: {error}'[:500]
                        code = _terminal_http(error)
                        if code:
                            stop = f'HTTP {code}：后续病例不再调用 API。'
                stages, gt = score_case_dir(case_dir, item['image'], item['label'], labels=labels,
                                            threshold=threshold, intensity_offset=intensity_offset)
                record['gt_checks'] = gt.checks
                record['gt_label_values'] = gt.label_values
                rows += _rows(case, stages)
                if mode in ('vlm', 'existing'):
                    identification[case] = _identification(case_dir)
                    record['identification'] = identification[case]
                    run_dir = case_dir / 'run'
                    if (run_dir / 'report.json').exists():   # per-case LLM-readable report with accuracy
                        (run_dir / 'evaluation.json').write_text(json.dumps(dict(
                            ground_truth_file=str(item['label']), labels=labels, stages=stages),
                            ensure_ascii=False, indent=2, default=str), encoding='utf-8')
                        from .llm_report import refresh_quietly
                        refresh_quietly(run_dir)
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'[:500]
        record['seconds'] = round(time.perf_counter() - started, 2)
        records.append(record)
        summary = write_outputs(out, meta, rows, records, {k: v for k, v in identification.items() if v})
        if progress:
            best = [r for r in rows if r['case'] == case and r['side'] in SIDES and r['stage'] in ('final', 'oracle')]
            text = ' '.join(f"{r['stage']}/{r['side']}={r['dice'] if r['dice'] is not None else '—'}" for r in best)
            progress(f"[{index}/{len(selected)}] {case} {record.get('error') or record.get('skipped') or text}")
    return summary


def main(argv=None):
    from . import oplog
    import sys as _sys
    oplog.log('command_line', program='evaluate', arguments=list(argv if argv is not None else _sys.argv[1:]))
    parser = argparse.ArgumentParser(description='Maxillary sinus accuracy evaluation against ground-truth labels')
    parser.add_argument('--dataset', required=True, help='Folder containing images/ and labels/')
    parser.add_argument('--out', help='Output folder (default: results/eval_<mode>_<UTC time>)')
    parser.add_argument('--mode', choices=['oracle', 'vlm', 'existing'], default='oracle')
    parser.add_argument('--cases', help='Comma-separated case IDs, e.g. P001,P004')
    parser.add_argument('--limit', type=int, help='Evaluate only the first N (unique) cases')
    parser.add_argument('--labels', default='1,2',
                        help='GT maxillary label values: "1,2" (sides from position) or "left=2,right=1"')
    parser.add_argument('--threshold', type=float, default=-300)
    parser.add_argument('--opening-mm', type=float, default=3.0, help='Only for --candidate-method opening')
    parser.add_argument('--candidate-method', choices=['watershed', 'opening'], default='watershed')
    parser.add_argument('--intensity-offset', type=float, default=0)
    parser.add_argument('--keep-duplicates', action='store_true', help='Do not skip voxel-identical scans')
    parser.add_argument('--keep-views', action='store_true', help='Keep oracle candidate PNGs')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--config')
    source.add_argument('--profile', help='Saved GUI profile name or ID (vlm mode)')
    parser.add_argument('--role-model', action='append', default=[], metavar='ROLE=PROFILE')
    parser.add_argument('--workflow')
    parser.add_argument('--allow-upload', action='store_true')
    args = parser.parse_args(argv)
    out = args.out or PROJECT_ROOT / 'results' / datetime.now(timezone.utc).strftime(f'eval_{args.mode}_%Y%m%d_%H%M%S')
    try:
        config_file, role_models = args.config, None
        if args.mode == 'vlm':
            from .cli import _profile_reference, parse_role_models
            config_file = _profile_reference(args.profile) if args.profile else args.config
            role_models = parse_role_models(args.role_model, args.workflow) or None
        summary = run_evaluation(args.dataset, out, mode=args.mode,
                                 cases=[c.strip() for c in args.cases.split(',')] if args.cases else None,
                                 limit=args.limit, labels=args.labels, threshold=args.threshold,
                                 opening_mm=args.opening_mm, intensity_offset=args.intensity_offset,
                                 dedupe=not args.keep_duplicates, keep_views=args.keep_views,
                                 config_file=config_file, workflow_file=args.workflow, role_models=role_models,
                                 allow_upload=args.allow_upload, candidate_method=args.candidate_method)
    except (ValueError, OSError) as error:
        parser.exit(1, f'评估未能开始：{error}\n')
    print(json.dumps(dict(output=str(Path(out).resolve()), evaluated_cases=summary['evaluated_cases'],
                          report=str(Path(out).resolve() / 'summary.md')), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
