"""Observable memory/plan/verification records, not hidden chain-of-thought."""


def make_plan(agent_id, memory, variants, energy):
    contexts = memory.get('contexts') or {}
    preference = contexts.get('general') or {}
    return dict(agent_id=agent_id, memory_retrieval=dict(
        enabled=memory.get('enabled', False), snapshot_sha256=memory.get('memory_sha256'),
        supporting_event_ids=preference.get('supporting_event_ids', []),
        unique_cases=preference.get('unique_cases', 0), adaptation_active=preference.get('adaptive', False)),
        observation=dict(variant_changes=variants, energy_diagnostics=energy),
        plan=['Inspect CT walls in three planes.',
              'Compare image-supported alternatives inside the fixed anchor envelope.',
              'Use matching-context confirmed physician preferences only as a soft tie-breaker.',
              'Keep unresolved anatomy and report it for human/independent review.'],
        hypotheses=[dict(option=k, test='Does this contour follow visible air/tissue and maxillary walls?')
                    for k in variants],
        invariants=['no new patient side', 'fixed anchor and protected core',
                    '1 mm shell and 12% total budget', 'independent final anatomy review'],
        preferred_general_option=preference.get('preferred_option'),
        operating_mode='personalized_evidence_review' if preference.get('adaptive') else 'evidence_first_cold_start',
        record_type='observable_plan_and_evidence_summary')


def reflect(agent_id, memory, decision, executions):
    preferred = (memory.get('contexts', {}).get('general') or {}).get('preferred_option')
    rejected = [e for e in executions if e['status'] == 'rejected']
    tension = bool(preferred and any(e['option'] not in (preferred, 'keep') for e in decision['edits']))
    questions = [dict(kind='guard_rejection', side=e['side'], plane=e.get('plane', 'axial'),
                      start=e.get('start', e.get('z_start')), end=e.get('end', e.get('z_end')),
                      reason=e.get('rejection_reason'), blocking=False) for e in rejected]
    if tension:
        questions.append(dict(kind='preference_anatomy_tension', blocking=False,
            reason='Selected image-supported option differs from general physician preference; ask physician to review the local context.'))
    return dict(agent_id=agent_id,
        requested_options=[e['option'] for e in decision['edits']],
        accepted_changed_voxels=sum(e['changed_voxels'] for e in executions),
        guard_rejections=[dict(index=e['index'], reason=e.get('rejection_reason')) for e in rejected],
        preference_tension=tension,
        human_review_questions=questions,
        unresolved_summary=decision['limitations'],
        next_action='retain_parent_for_rejected_edits_and_flag_review' if rejected else 'independent_anatomy_review',
        long_term_memory_updated=False,
        memory_update_rule='Only explicit human-confirmed feedback; never learn from this automatic decision.',
        record_type='observable_verification_and_reflection_summary')
