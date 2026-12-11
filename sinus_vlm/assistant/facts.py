"""Compact, verified facts about a case — the only knowledge the report/QA agents get.

Built from the local result files (llm_report.collect). Numbers are rounded and
named so a language model can phrase them clinically without inventing values.
"""
from ..llm_report import collect


def _round(value, digits=2):
    return None if value is None else round(float(value), digits)


def _side_metrics(block, side):
    m = ((block or {}).get('sides') or {}).get(side) or {}
    return {k: _round(m.get(k), 3) for k in ('dice', 'iou', 'precision', 'recall')} | \
           {k: _round(m.get(k), 2) for k in ('hd95_mm', 'assd_mm', 'pred_ml', 'gt_ml')}


def case_facts(job_dir, doctor_id='dr_a'):
    data = collect(job_dir, doctor_id)
    volumes = data.get('volumes_ml') or {}
    phys = data.get('physician') or {}
    current = phys.get('volumes_ml') or volumes
    stages = ((data.get('accuracy') or {}).get('stages') or {})
    review = data.get('anatomy_review') or {}
    escalations = []
    ident = (data.get('identifier') or {}).get('view_policy') or {}
    if ident.get('escalated'):
        escalations.append(f"identifier ({ident.get('trigger')})")
    for agent in data.get('refinement') or []:
        if (agent.get('view_policy') or {}).get('escalated'):
            escalations.append(agent['agent'])
    lobes = data.get('lobe_pruning') or {}
    removed = {side: round(sum(l['volume_ml'] or 0 for l in rows if l.get('action') == 'drop'), 2)
               for side, rows in (lobes.get('sides') or {}).items()}
    facts = dict(
        case=data['input'].get('ct'), status=data['job'].get('status'),
        spacing_mm=data['input'].get('spacing_mm'),
        target='aerated (air-filled) lumen of each maxillary sinus; mucosa and fluid are not included',
        volumes_ml={s: _round(v) for s, v in (current or {}).items()},
        initial_volumes_ml={s: _round(v) for s, v in volumes.items()},
        left_right_ratio=_round(current['left'] / current['right'], 2) if current.get('left') and current.get('right') else None,
        missing_sides=data.get('missing_sides') or [],
        sides_selected_by_anatomical_prior=[f.get('side') for f in (data.get('completion') or {}).get('filled') or []],
        anatomy_review=dict(kept=review.get('accepted_sides'), removed=review.get('rejected_sides'),
                            confirmed=review.get('confirmed_sides'), kept_but_flagged_for_review=review.get('flagged_sides'),
                            contamination={v.get('side'): v.get('contamination') for v in review.get('verdicts') or []}),
        peripheral_air_removed_ml=removed,
        sinus_nasal_boundary=(dict(
            note='the boundary at each opening (ostium) is predicted: the mask is closed in the plane of the medial wall',
            air_removed_beyond_boundary_ml=(data['ostium_gate'] or {}).get('removed_ml'),
            openings=[{k: d.get(k) for k in ('side', 'structure', 'medial_wall_visible', 'final_cut', 'rule')}
                      for d in (data['ostium_gate'] or {}).get('decisions') or []],
            decided_by='ostium agents' if (data['ostium_gate'] or {}).get('api_called') else 'validated default cut')
            if data.get('ostium_gate') else None),
        boundary_edits={a['agent']: a.get('changed_voxels') for a in data.get('refinement') or []},
        extra_views_requested_by=escalations,
        mesh_volume_difference_pct={s: m.get('mesh_volume_difference_pct') for s, m in (data.get('meshes') or {}).items()},
        reference_comparison=({'final': {s: _side_metrics(stages.get('final'), s) for s in ('left', 'right')}}
                              if stages.get('final') else None),
        revision=dict(id=phys.get('current_revision_id', 'baseline'),
                      accuracy={s: _side_metrics(phys.get('accuracy'), s) for s in ('left', 'right')}
                      if phys.get('accuracy') else None,
                      edits=[dict(request=t['user'], status=t['status'], change=t.get('proposal'))
                             for t in phys.get('turns') or []][-8:]),
        models=sorted({f"{m['provider']}/{m['model']}" for m in data.get('models') or []}),
        warnings=data.get('warnings') or [],
    )
    return facts
