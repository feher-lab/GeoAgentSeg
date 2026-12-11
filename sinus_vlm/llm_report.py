"""One LLM-readable report per job: every metric the GUI no longer shows.

Writes ``report_for_llm.md`` (Markdown with fixed headings, tables and a final
JSON block) and ``metrics.json`` (the same data) into the job directory. It is
rebuilt when a job finishes and after every conversation turn, confirmed
revision or undo, so another LLM can read the current state of the case.
Only local files are read; no API is called and no credential is included.
"""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

REPORT_NAME = 'report_for_llm.md'
METRICS_NAME = 'metrics.json'
SIDES = ('left', 'right')
STAGE_LABELS = {'unpruned': 'identifier (before lobe pruning)', 'pruned': 'after lobe pruning (before the ostium gate)',
                'gated': 'after the ostium gate', 'coarse': 'input to the boundary agents',
                'boundary': 'after boundary agent', 'coordinated': 'after slice coordinator',
                'final': 'final export (after anatomy review)', 'current_revision': 'current physician revision'}


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _name(path):
    return Path(str(path)).name if path else None


def _num(value, digits=3):
    return '—' if value is None else (f'{value:.{digits}f}' if isinstance(value, (int, float)) else str(value))


def _locate(job_or_result):
    path = Path(job_or_result).resolve()
    if (path / 'job.json').exists():
        return path, path / 'result'
    if path.name == 'result' and (path.parent / 'job.json').exists():
        return path.parent, path
    return path, path        # CLI run directory: report lives next to the results


def _view(record):
    if not isinstance(record, dict):
        return None
    return dict(escalated=bool(record.get('escalated')), trigger=record.get('trigger'),
                planes=record.get('planes_supplied'), primary_images=[_name(p) for p in record.get('primary_images') or []],
                supplementary_images=[_name(p) for p in record.get('supplementary_images') or []])


def _revision_state(result, doctor_id, request, evaluation):
    """Current physician revision, its volumes and (if a GT exists) its accuracy."""
    from .doctor_iterations import current_revision
    from .conversation import read_turns
    if not doctor_id or not (result / 'maxillary_mask.nii.gz').is_file():
        return None
    try:
        state = current_revision(result, doctor_id)
    except (OSError, ValueError, KeyError):
        return None
    turns = []
    for turn in read_turns(result, doctor_id):
        proposal = turn.get('proposal') or {}
        turns.append(dict(turn_id=turn['turn_id'], time_utc=turn.get('created_utc'), user=turn.get('user'),
            assistant=turn.get('assistant'), status=turn.get('status'),
            view_policy=_view(turn.get('view_policy')),
            proposal=dict(side=proposal.get('side'), option=proposal.get('option'),
                          plane=proposal.get('plane', 'axial'), start=proposal.get('start', proposal.get('z_start')),
                          end=proposal.get('end', proposal.get('z_end')), changed_voxels=proposal.get('changed_voxels'))
                     if proposal else None))
    block = dict(doctor_id=doctor_id, current_revision_id=state.get('current_revision_id', 'baseline'),
                 session_version=state.get('version', 0), turns=turns)
    mask_path = Path(state.get('mask_path') or result / 'maxillary_mask.nii.gz')
    if block['current_revision_id'] != 'baseline' and mask_path.is_file():
        import nibabel as nib
        image = nib.as_closest_canonical(nib.load(str(mask_path)))
        data = np.asanyarray(image.dataobj)
        voxel_ml = abs(float(np.linalg.det(image.affine[:3, :3]))) / 1000
        block['volumes_ml'] = {side: round(float(np.count_nonzero(data == label)) * voxel_ml, 3)
                               for label, side in ((1, 'left'), (2, 'right'))}
        if evaluation and evaluation.get('ground_truth_file') and request:
            try:
                from .evaluation import evaluate_mask_file, load_ground_truth
                gt = load_ground_truth(evaluation['ground_truth_file'], request['ct'],
                                       labels=evaluation.get('labels') or '1,2',
                                       threshold=request.get('threshold', -300),
                                       intensity_offset=request.get('intensity_offset', 0))
                block['accuracy'] = evaluate_mask_file(mask_path, gt)
            except Exception as error:   # accuracy is optional; never block the report
                block['accuracy_error'] = f'{type(error).__name__}: {error}'[:300]
    return block


def collect(job_or_result, doctor_id=None):
    """Gather every metric into one JSON-serialisable dict."""
    job_dir, result = _locate(job_or_result)
    job = _json(job_dir / 'job.json') or {}
    request = _json(job_dir / 'request.json') or job.get('request') or {}
    report = _json(result / 'report.json') or {}
    evaluation = _json(job_dir / 'evaluation.json')
    selection = _json(result / 'selection.json') or {}
    provenance = selection.get('provenance') or {}
    candidates = (_json(result / 'candidates.json') or {}).get('candidates') or []
    refinement = _json(result / 'refinement_audit.json') or {}
    review = _json(result / 'agent_audit.json') or {}
    lobes = _json(result / 'agent_refinement' / 'lobe_pruning' / 'audit.json') or {}
    gate = _json(result / 'agent_refinement' / 'ostium_gate' / 'audit.json') or {}
    quality = _json(result / 'input_quality.json') or {}
    export = _json(result / 'export_quality.json') or {}
    doctor_id = doctor_id or request.get('doctor_id') or 'dr_a'

    models = report.get('models') or (job.get('api') or {}).get('roles') or []
    data = dict(
        report_version=1, generated_utc=datetime.now(timezone.utc).isoformat(),
        conventions=dict(target='patient left/right maxillary sinus AERATED AIR SPACE (not mucosa/fluid)',
                         labels={'1': 'patient left', '2': 'patient right'},
                         coordinates='canonical RAS voxel indices: x→patient right, y→anterior (coronal index), z→superior (axial index)',
                         view_policy='coronal-first: every VLM role sees coronal images first; axial/sagittal only after an uncertain answer',
                         volumes='voxel-exact (mL); meshes are smoothed for display only'),
        job=dict(id=job.get('id'), status=job.get('status') or (_json(result / 'status.json') or {}).get('status'),
                 phase=job.get('phase'), message=job.get('message'), created_utc=job.get('created_utc'),
                 updated_utc=job.get('updated_utc'), job_dir=str(job_dir)),
        input=dict(ct=_name(request.get('ct') or quality.get('input_path')), sha256=quality.get('input_sha256'),
                   canonical_shape=quality.get('canonical_shape') or report.get('canonical_shape'),
                   spacing_mm=quality.get('spacing_mm') or report.get('spacing_mm'),
                   intensity_offset=request.get('intensity_offset', report.get('intensity_offset')),
                   threshold=report.get('threshold_working_intensity', request.get('threshold')),
                   user_instruction=report.get('user_instruction') or request.get('user_instruction')),
        models=[dict(role=m.get('role'), provider=m.get('provider'), model=m.get('model'),
                     api_format=m.get('api_format'), source=m.get('source')) for m in models],
        api=dict(response_ids=provenance.get('response_ids'), usage=provenance.get('usage'),
                 api_calls=review.get('api_calls')),
        candidates=dict(method=report.get('candidate_method'), count=len(candidates),
                        items=[dict(id=c.get('id'), volume_ml=c.get('volume_ml'), center_ras_mm=c.get('center_ras_mm'))
                               for c in candidates]),
        ostium_gate=dict(api_called=gate.get('api_called'), removed_ml=gate.get('removed_ml'),
                         openings_reviewed=gate.get('openings_reviewed'), failures=gate.get('failures'),
                         view_policy=_view(gate.get('view_policy')),
                         decisions=[dict(side=d.get('side'), site_id=d.get('site_id'),
                                         structure=(d.get('locator') or {}).get('structure'),
                                         medial_wall_visible=(d.get('locator') or {}).get('medial_wall_visible'),
                                         locator_cut=(d.get('locator') or {}).get('cut'),
                                         locator_confidence=(d.get('locator') or {}).get('confidence'),
                                         critic=(d.get('critic') or {}).get('adjust'),
                                         final_cut=d.get('final_cut'), rule=d.get('rule'),
                                         reason=(d.get('locator') or {}).get('reason'))
                                    for d in gate.get('decisions') or []],
                         default_sites={side: sum(1 for r in (block or {}).get('sites', []) if r.get('decided_by') == 'tool_default')
                                        for side, block in (gate.get('sides') or {}).items()}) if gate else None,
        identifier=dict(selections=report.get('selections') or selection.get('selections'),
                        coronal_pass=provenance.get('coronal_pass'), view_policy=_view(provenance.get('view_policy'))),
        lobe_pruning=dict(api_called=lobes.get('api_called'), view_policy=_view(lobes.get('view_policy')),
                          sides={side: [dict(lobe_id=l.get('lobe_id'), volume_ml=l.get('volume_ml'),
                                             position=l.get('position'), category=l.get('category'),
                                             action=l.get('action'), decided_by=l.get('decided_by'))
                                        for l in (block or {}).get('lobes', [])]
                                 for side, block in (lobes.get('sides') or {}).items()}) if lobes else None,
        refinement=[dict(agent=key, role=stage.get('agent_role'), kind=stage.get('kind'),
                         assessment=(stage.get('decision') or {}).get('assessment'),
                         limitations=(stage.get('decision') or {}).get('limitations'),
                         edits=[dict(side=e.get('side'), plane=e.get('plane', 'axial'), start=e.get('start', e.get('z_start')),
                                     end=e.get('end', e.get('z_end')), option=e.get('option'), status=e.get('status'),
                                     changed_voxels=e.get('changed_voxels'), reason=e.get('reason'),
                                     rejection_reason=e.get('rejection_reason')) for e in stage.get('edits') or []],
                         changed_voxels=(stage.get('change_statistics') or {}).get('total_changed_voxels'),
                         view_policy=_view(stage.get('view_policy')))
                    for key, stage in (refinement.get('agents') or {}).items()],
        coordinator_coverage={k: (refinement.get('coverage') or {}).get(k) for k in
                              ('plane', 'first_slice', 'last_slice', 'slice_count', 'no_subsampling')}
                             if refinement.get('coverage') else None,
        anatomy_review=dict(accepted_sides=review.get('accepted_sides'), rejected_sides=review.get('rejected_sides'),
                            confirmed_sides=review.get('confirmed_sides'), flagged_sides=review.get('flagged_sides'),
                            decisions=review.get('decisions'),
                            verdicts=((review.get('reviewer_provenance') or {}).get('raw_response') or {}).get('verdicts'),
                            view_policy=review.get('view_policy')) if review else None,
        volumes_ml=report.get('volumes_ml'),
        meshes={side: {k: m.get(k) for k in ('watertight', 'vertices', 'faces', 'mask_volume_ml', 'mesh_volume_ml',
                                            'mesh_volume_difference_pct', 'touches_volume_boundary')}
                for side, m in ((export.get('meshes') or report.get('meshes') or {}).items())},
        accuracy=dict(ground_truth=_name(evaluation.get('ground_truth_file')), stages=evaluation.get('stages'))
                 if evaluation else None,
        warnings=report.get('warnings') or [],
        missing_sides=report.get('missing_sides') or [],
        completion=report.get('completion'),
        files=dict(mask='result/maxillary_mask.nii.gz', meshes=['result/left_maxillary.stl', 'result/right_maxillary.stl'],
                   model_3d='result/model_3d.html', logs='result/logs/'),
    )
    data['physician'] = _revision_state(result, doctor_id, request, evaluation)
    return data


def _table(rows, header):
    lines = ['', '| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows]
    return lines


def render_markdown(data):
    job, inp = data['job'], data['input']
    vol = data.get('volumes_ml') or {}
    final = ((data.get('accuracy') or {}).get('stages') or {}).get('final') or {}
    phys = data.get('physician') or {}
    current = phys.get('volumes_ml')
    out = ['# Maxillary sinus segmentation report (for LLM reading)', '',
           '> Fixed headings; all numbers come from local result files. A machine-readable copy is the JSON block at the end '
           'and `metrics.json`. Target: aerated air space of the patient left/right maxillary sinus. '
           'Coordinates are canonical RAS voxel indices (y = coronal index, z = axial index).', '',
           '## 1. Summary', '',
           f"- Case: `{inp.get('ct')}` · job `{job.get('id')}` · status **{job.get('status')}**",
           f"- Models: " + ('; '.join(f"{m['role']}={m['provider']}/{m['model']}" for m in data['models']) or '—'),
           f"- Final volumes (mL): left {_num(vol.get('left'), 2)}, right {_num(vol.get('right'), 2)}",
           f"- Final Dice vs ground truth: left {_num((final.get('sides') or {}).get('left', {}).get('dice'))}, "
           f"right {_num((final.get('sides') or {}).get('right', {}).get('dice'))}" if final else '- Ground truth: not available',
           f"- Physician revision: `{phys.get('current_revision_id', 'baseline')}`"
           + (f" · volumes left {_num(current.get('left'), 2)} / right {_num(current.get('right'), 2)} mL" if current else ''),
           f"- Warnings: {len(data['warnings'])} · missing sides: {', '.join(data['missing_sides']) or 'none'}", '']
    out += ['## 2. Input CT', '',
            f"- Canonical shape {inp.get('canonical_shape')} · spacing {inp.get('spacing_mm')} mm",
            f"- Intensity offset {inp.get('intensity_offset')} · working threshold {inp.get('threshold')}",
            f"- User instruction: {inp.get('user_instruction') or '—'}", '']
    out += ['## 3. Models and API usage', '']
    out += _table([[m['role'], m['provider'], m['model'], m['api_format'], m['source']] for m in data['models']],
                  ['role', 'provider', 'model', 'protocol', 'source']) if data['models'] else ['—']
    out += ['', f"- API calls: {data['api'].get('api_calls') or '—'} · usage: `{json.dumps(data['api'].get('usage'), ensure_ascii=False)}`", '']
    ident = data['identifier']
    out += ['## 4. Candidates and identification', '',
            f"- Candidate method {data['candidates']['method']} · {data['candidates']['count']} candidates"]
    out += _table([[c['id'], _num(c['volume_ml'], 2), c['center_ras_mm']] for c in data['candidates']['items']],
                  ['id', 'volume mL', 'center RAS mm'])
    out += ['', 'Selections:']
    out += _table([[s.get('side'), s.get('candidate_id'), _num(s.get('confidence'), 2), s.get('reason')]
                   for s in ident.get('selections') or []], ['side', 'candidate', 'confidence', 'reason'])
    out += ['', f"- View policy: `{json.dumps(ident.get('view_policy'), ensure_ascii=False)}`", '']
    if data.get('lobe_pruning'):
        lp = data['lobe_pruning']
        out += ['## 5. Lobe pruning', '', f"- Lobe agent called: {lp['api_called']}"]
        out += _table([[side, l['lobe_id'], _num(l['volume_ml'], 2), '/'.join(l['position'] or []), l['category'],
                        l['action'], l['decided_by']] for side, rows in lp['sides'].items() for l in rows],
                      ['side', 'lobe', 'mL', 'position', 'category', 'action', 'decided by'])
        out += ['']
    if data.get('ostium_gate'):
        og = data['ostium_gate']
        out += ['## 5b. Ostium gate (sinus / nasal-cavity boundary)', '',
                f"- Agents called: {og['api_called']} · openings reviewed: {og['openings_reviewed']} · "
                f"air removed beyond the predicted boundary (mL): `{json.dumps(og['removed_ml'])}` · "
                f"openings cut at the default: `{json.dumps(og['default_sites'])}` · failures: `{json.dumps(og['failures'])}`"]
        out += _table([[d['side'], d['site_id'], d['structure'], d['medial_wall_visible'], d['locator_cut'],
                        _num(d['locator_confidence'], 2), d['critic'], d['final_cut'], d['rule'], d['reason']]
                       for d in og['decisions']],
                      ['side', 'opening', 'structure', 'wall seen', 'locator', 'conf.', 'critic', 'final', 'rule', 'reason'])
        out += ['']
    out += ['## 6. Boundary and slice agents', '']
    for agent in data['refinement']:
        out += [f"### {agent['agent']} ({agent['kind']})",
                f"- Changed voxels: {agent['changed_voxels']} · view policy: `{json.dumps(agent['view_policy'], ensure_ascii=False)}`",
                f"- Assessment: {agent['assessment'] or '—'}", f"- Limitations: {agent['limitations'] or '—'}"]
        if agent['edits']:
            out += _table([[e['side'], e['plane'], f"{e['start']}–{e['end']}", e['option'], e['status'],
                            e['changed_voxels'], e['rejection_reason'] or e['reason']] for e in agent['edits']],
                          ['side', 'plane', 'range', 'option', 'status', 'changed', 'reason'])
        out += ['']
    if data.get('coordinator_coverage'):
        out += [f"- Slice coordinator coverage: `{json.dumps(data['coordinator_coverage'])}`", '']
    if data.get('anatomy_review'):
        ar = data['anatomy_review']
        out += ['## 7. Final anatomy review', '',
                f"- Accepted: {ar.get('accepted_sides')} · rejected: {ar.get('rejected_sides')} · view policy: `{json.dumps(ar.get('view_policy'), ensure_ascii=False)}`"]
        out += _table([[v.get('side'), v.get('candidate_id'), v.get('decision'), v.get('structure'), v.get('purity'),
                        ','.join(v.get('contamination') or []) or '—', v.get('reason')] for v in ar.get('verdicts') or []],
                      ['side', 'candidate', 'decision', 'structure', 'purity', 'contamination', 'reason'])
        out += ['']
    out += ['## 8. Volumes and 3D meshes', '']
    out += _table([[side, _num(m.get('mask_volume_ml'), 3), _num(m.get('mesh_volume_ml'), 3),
                    _num(m.get('mesh_volume_difference_pct'), 2), m.get('watertight'), m.get('vertices')]
                   for side, m in data['meshes'].items()],
                  ['side', 'mask mL', 'mesh mL', 'mesh−mask %', 'watertight', 'vertices']) if data['meshes'] else ['—']
    out += ['']
    out += ['## 9. Accuracy against ground truth', '']
    if data.get('accuracy') and data['accuracy'].get('stages'):
        rows = []
        stages = dict(data['accuracy']['stages'])
        if (phys.get('accuracy') or {}).get('sides'):
            stages['current_revision'] = phys['accuracy']
        for stage, block in stages.items():
            for side in SIDES:
                m = (block.get('sides') or {}).get(side) or {}
                rows.append([STAGE_LABELS.get(stage, stage), side, _num(m.get('dice')), _num(m.get('iou')),
                             _num(m.get('precision')), _num(m.get('recall')), _num(m.get('hd95_mm'), 2),
                             _num(m.get('assd_mm'), 2), _num(m.get('pred_ml'), 2), _num(m.get('gt_ml'), 2)])
        out += [f"- Ground truth file: `{data['accuracy']['ground_truth']}`"]
        out += _table(rows, ['stage', 'side', 'Dice', 'IoU', 'precision', 'recall', 'HD95 mm', 'ASSD mm', 'pred mL', 'GT mL'])
    else:
        out += ['No ground-truth label was available for this case.']
    out += ['', '## 10. Physician conversation and revisions', '']
    if phys.get('turns'):
        for turn in phys['turns']:
            p = turn.get('proposal')
            out += [f"- [{turn['status']}] **user:** {turn['user']}", f"  **agent:** {turn['assistant'] or '—'}"]
            if p:
                out += [f"  proposal: {p['side']} {p['option']} on {p['plane']} {p['start']}–{p['end']}, {p['changed_voxels']} voxels"]
            if turn.get('view_policy') and turn['view_policy'].get('escalated'):
                out += [f"  view policy: escalated ({turn['view_policy'].get('trigger')})"]
    else:
        out += ['No conversation turns yet.']
    out += ['', '## 11. Warnings and limitations', '']
    out += [f'- {w}' for w in data['warnings']] or ['- none recorded']
    out += ['', '## 12. Files (relative to the job directory)', '']
    out += [f"- {k}: `{v}`" for k, v in data['files'].items()]
    out += ['', '## Appendix: machine-readable metrics', '', '```json',
            json.dumps(data, ensure_ascii=False, indent=1, default=str), '```', '']
    return '\n'.join(out)


def write_llm_report(job_or_result, doctor_id=None):
    """Write report_for_llm.md and metrics.json; returns the Markdown path."""
    from .audit import sanitize
    data = sanitize(collect(job_or_result, doctor_id))
    job_dir, _ = _locate(job_or_result)
    (job_dir / METRICS_NAME).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    path = job_dir / REPORT_NAME
    path.write_text(render_markdown(data), encoding='utf-8')
    return path


def refresh_quietly(job_or_result, doctor_id=None):
    """Best-effort refresh after an interaction; never breaks the caller."""
    try:
        return write_llm_report(job_or_result, doctor_id)
    except Exception:
        return None
