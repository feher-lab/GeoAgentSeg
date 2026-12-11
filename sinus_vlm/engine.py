"""Composable segmentation stages and orchestration, independent of the UI.

No stage substitutes a local anatomical selector after a commercial API failure.
The existing geometry/segmentation algorithms live in core.py and visuals.py.
"""
import hashlib
import json
import os
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from .core import load_volume, propose, save_native_mask, segment, validate_selection
from .domain import CaseSelection, PreparedCase, ProgressCallback, RunOptions
from .visuals import candidate_pages, export_meshes, overlay_preview
from .audit import RunAudit, get_audit, record_event


TERMINAL_PHASES = frozenset({'completed', 'failed', 'abstained'})
PHASE_PROGRESS = {
    'queued': 0.0, 'loading': 0.05, 'proposing': 0.15, 'locating': 0.45,
    'segmenting': 0.70, 'lobe_pruning': 0.71, 'ostium_gate': 0.715, 'boundary_refining': 0.72, 'slice_coordinating': 0.75,
    'reviewing': 0.79, 'exporting': 0.82, 'completed': 1.0,
}
PHASE_MESSAGES = {
    'queued': '任务已准备，等待开始。',
    'loading': '正在读取 CT 并检查空间信息。',
    'proposing': '正在提取三维含气候选并生成检查图。',
    'locating': '正在调用所选模型定位双侧上颌窦。',
    'segmenting': '正在生成与原 CT 对齐的分割 mask。',
    'lobe_pruning': '正在修剪经窦口漏入筛窦或鼻腔的外围小叶（不确定的小叶交由小叶复核 agent）。',
    'ostium_gate': '正在预测上颌窦与鼻腔在窦口处的分界（定位 agent + 边界评审 agent）。',
    'boundary_refining': '正在由局部边界 agent 放大检查并优化上颌窦边界。',
    'slice_coordinating': '正在由连续切片 agent 统筹检查相邻切片并优化三维连续性。',
    'reviewing': '正在由独立复核 agent 检查上颌窦身份及 mask 是否混入其他结构。',
    'exporting': '正在保存 mask、叠加预览、三维模型和报告。',
    'completed': '处理已完成。',
    'failed': '处理失败，请检查任务中的错误详情。',
    'abstained': '模型未选择候选，本次未生成 mask。',
}


def write_json(path, value):
    """Replace atomically so progress readers never see a partial JSON file."""
    path = Path(path)
    journal = get_audit()
    if journal is not None:
        value = journal.sanitize(value)
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    temporary = path.with_name(path.name + '.tmp')
    try:
        temporary.write_text(encoded, encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class RunProgress:
    """Persist safe stage messages and optionally notify an in-process observer."""

    def __init__(self, output: Path, callback: ProgressCallback | None = None):
        self.output = output
        self.callback = callback
        self.phase = 'queued'
        self.progress = 0.0

    def update(self, phase: str, message: str | None = None):
        if phase not in PHASE_MESSAGES:
            raise ValueError('Unknown run phase.')
        self.phase = phase
        self.progress = PHASE_PROGRESS.get(phase, self.progress)
        snapshot = dict(status=phase, phase=phase, progress=self.progress,
                        message=message or PHASE_MESSAGES[phase],
                        updated_utc=datetime.now(timezone.utc).isoformat())
        if phase == 'abstained':
            snapshot['reason'] = PHASE_MESSAGES[phase]
        write_json(self.output / 'status.json', snapshot)
        record_event('progress', **snapshot)
        from . import oplog
        oplog.log('pipeline_stage', job=self.output.parent.name, stage=phase, progress=self.progress)
        if self.callback:
            # Observers report progress; they do not own or interrupt this run.
            try:
                self.callback(snapshot.copy())
            except Exception:
                pass


def prepare_case(options: RunOptions, progress: RunProgress | None = None, advisor_config=None) -> PreparedCase:
    """Load CT, propose components and create the model-neutral request bundle."""
    from .vlm import make_request

    if progress:
        progress.update('loading')
    volume = load_volume(options.ct, options.intensity_offset)
    if volume.auto_offset:
        from . import oplog
        record_event('intensity_auto_calibrated', offset=volume.auto_offset)
        oplog.log('intensity_auto_calibrated', ct=Path(str(options.ct)).name, offset_added=volume.auto_offset,
                  reason='no air-like values at offset 0; darkest region near 0')
    if progress:
        progress.update('proposing')
    # Calibration agent: measure, try bounded settings, keep the one under which the
    # sinuses can be found. Later stages use the calibrated options.
    from dataclasses import replace
    from .calibration import calibrate_and_propose
    method = getattr(options, 'candidate_method', 'watershed')
    components, candidates, calibration = calibrate_and_propose(
        volume, lambda v, t: propose(v, t, options.opening_mm, method=method), options.threshold,
        advisor_config=advisor_config)
    calibration['loaded_auto_offset'] = volume.auto_offset
    calibration['effective_intensity_offset'] = float(options.intensity_offset) + volume.auto_offset + calibration['offset_delta']
    write_json(options.output / 'calibration.json', calibration)
    record_event('calibration', audit=calibration)
    if calibration.get('changed') or len(calibration['trials']) > 1:
        from . import oplog
        oplog.log('calibration', ct=Path(str(options.ct)).name, chosen=calibration.get('chosen'),
                  trials=[dict(offset=t['offset_delta'], threshold=t['threshold'], sides=t['sides_found']) for t in calibration['trials']])
    options = replace(options, threshold=calibration['threshold'],
                      intensity_offset=calibration['effective_intensity_offset'])
    if components is None:
        components = np.zeros(volume.small.shape, np.int32)
    write_json(options.output / 'candidates.json', dict(
        candidates=candidates, canonical_shape=list(volume.data.shape),
        affine_ras_mm=volume.canonical.affine.tolist()))
    pages = candidate_pages(volume, components, candidates, options.output / 'candidate_views')
    supplementary = candidate_pages(volume, components, candidates, options.output / 'candidate_views' / 'supplementary',
                                    planes='triplanar')
    if not candidates:
        stats = calibration['statistics']
        raise ValueError('No air candidates found. The calibration agent tried '
                         + '; '.join(f"offset {t['offset_delta']:+.0f} / threshold {t['threshold']:.0f}" for t in calibration['trials'])
                         + f". Measured values: darkest {stats['percentiles']['1']}, median {stats['percentiles']['50']}, "
                         f"air peak {stats['air_peak']}, tissue peak {stats['tissue_peak']}. "
                         'Check that the file is a head CT and set the intensity offset and air threshold in Settings.')
    request = make_request(candidates, [page.relative_to(options.output) for page in pages])
    request['supplementary_images'] = [str(page.relative_to(options.output)) for page in supplementary]
    write_json(options.output / 'vlm_request.json', request)
    record_event('candidates_prepared', count=len(candidates), candidates=candidates,
                 images=[str(path) for path in pages], supplementary_images=[str(path) for path in supplementary])
    return PreparedCase(options, volume, components, candidates, pages, supplementary_image_paths=supplementary)


SECOND_LOOK_NOTE = ('SECOND LOOK. An automatic position check disagrees with a first reading of this case. Only the '
                    'disputed candidates are shown now, on coronal sheets followed by axial/coronal/sagittal sheets. '
                    'Decide again from the anatomy alone: the maxillary sinus is the air cavity below the orbit floor, '
                    'lateral to the nasal cavity and inferior turbinate, above the upper teeth. A small sinus is still '
                    'the maxillary sinus if it is in that position; ethmoid cells lie medial to the orbit, higher up.')


def _second_look(case, selection, api_config, journal):
    """Ask the identifier once more when its choice contradicts the anatomical prior.

    Only the disputed candidates are shown (the model's and the prior's, both sides), with all three
    planes. The second answer is final for the disputed sides; whether the two looks agreed is recorded
    and a remaining disagreement escalates to the boundary agents and to the report.
    """
    from .completion import cross_check
    from .sinus_agents import identify_maxillary_sinuses
    disputes = cross_check(case.volume, case.candidates, selection.selections)
    if not disputes:
        return selection
    ids = sorted({d[key] for d in disputes for key in ('chosen_id', 'prior_id')}
                 | {s['candidate_id'] for s in selection.selections})
    subset = [c for c in case.candidates if c['id'] in ids]
    folder = case.options.output / 'candidate_views' / 'second_look'
    pages = candidate_pages(case.volume, case.components, subset, folder)
    extra = candidate_pages(case.volume, case.components, subset, folder / 'supplementary', planes='triplanar')
    record = dict(disputes=disputes, candidates_shown=ids, outcome=None)
    try:
        again, meta = identify_maxillary_sinuses(subset, pages, api_config, user_instruction=SECOND_LOOK_NOTE,
                                                 supplementary_image_paths=extra)
    except Exception as error:        # the first reading stands; the doubt is kept for later stages
        record.update(outcome='second_look_failed', error=type(error).__name__)
        again = None
    disputed = {d['side']: d for d in disputes}
    final = []
    for item in selection.selections:
        item = dict(item)
        dispute = disputed.get(item['side'])
        if dispute:
            second = next((s for s in again or [] if s['side'] == item['side']), None)
            if second and second['candidate_id'] != item['candidate_id']:
                item = dict(second, first_choice=dispute['chosen_id'])
                item['second_look'] = 'changed' if second['candidate_id'] == dispute['prior_id'] else 'disagreement'
            else:
                item['second_look'] = 'disagreement'      # kept against the prior: flag it
        final.append(item)
    used = [s['candidate_id'] for s in final]
    if len(set(used)) != len(used):                        # never one cavity for both sides
        record['outcome'] = 'second_look_inconsistent'
        final = [dict(s, second_look='disagreement') if s['side'] in disputed else dict(s) for s in selection.selections]
    record['outcome'] = record['outcome'] or 'resolved'
    record['result'] = [dict(side=s['side'], candidate_id=s['candidate_id'], second_look=s.get('second_look')) for s in final]
    journal.event('identification_second_look', audit=record)
    return CaseSelection(final, dict(selection.provenance, second_look=record))


REFINEMENT_POLICY = 'on_demand'      # 'on_demand' | 'always' | 'never'


def refinement_reasons(selection):
    """Why the boundary agents should run for this case (empty list: no stage reported doubt)."""
    reasons = []
    provenance = selection.provenance or {}
    for item in selection.selections:
        if item.get('source') == 'anatomical_completion':
            reasons.append(f"{item['side']} side was filled by the anatomical prior")
        if item.get('second_look') == 'disagreement':
            reasons.append(f"{item['side']}: identifier and anatomical prior disagree")
    gate = provenance.get('ostium_gate') or {}
    if gate.get('failures'):
        reasons.append('ostium agents failed: ' + ', '.join(str(f.get('agent')) for f in gate['failures']))
    for decision in gate.get('decisions') or []:
        locator = decision.get('locator') or {}
        if locator.get('structure') in ('uncertain', 'wall_defect', 'ethmoid_connection') or \
                (locator and locator.get('confidence', 1) < 0.6):
            reasons.append(f"ostium: {decision.get('side')} opening {decision.get('site_id')} is {locator.get('structure')}")
    lobes = provenance.get('lobe_pruning') or {}
    if lobes.get('api_called') and any(d.get('action') == 'keep' and d.get('confidence', 1) < 0.6 for d in lobes.get('decisions') or []):
        reasons.append('lobe review kept an uncertain lobe')
    return reasons[:6]


from .local_interface import InterfaceConfigError

ANSWER_ERRORS = ('Expected JSON object with selections list', 'Each selection must be an object',
                 'Unknown, non-integer or duplicate candidate ID', 'Each patient side can be selected once',
                 'Confidence must be null or finite', 'Expecting value', 'Extra data', 'Unterminated string', 'Expecting')


def _is_answer_error(error):
    return isinstance(error, json.JSONDecodeError) or any(str(error).startswith(text) for text in ANSWER_ERRORS)


def select_candidates(case: PreparedCase, api_config=None) -> CaseSelection:
    """Use the explicit API or reviewed manual JSON; never guess on failure."""
    options = case.options
    if options.mode == 'vlm':
        from .sinus_agents import identify_maxillary_sinuses
        kwargs={'user_instruction':options.user_instruction} if options.user_instruction else {}
        kwargs['supplementary_image_paths'] = list(getattr(case, 'supplementary_image_paths', []) or [])
        try:
            selections, provenance = identify_maxillary_sinuses(case.candidates, case.image_paths, api_config,**kwargs)
        except Exception as error:
            from .api_clients import provider_refused
            if provider_refused(error):
                # The provider's content filter refused the images: same as no usable answer -
                # the anatomical prior places both sides and the report says so.
                return CaseSelection([], dict(identifier_refused_by_provider=str(error)[:200]))
            if not isinstance(error, (ValueError, json.JSONDecodeError)):
                raise
            if isinstance(error, InterfaceConfigError) or not _is_answer_error(error):
                raise
            # The model answered, but not with a usable selection (unknown or repeated candidate ID,
            # malformed JSON). The case is not lost: the anatomical prior fills both sides next.
            journal_note = dict(identifier_answer_unusable=str(error)[:200])
            return CaseSelection([], journal_note)
        return CaseSelection(selections, provenance)
    if options.mode == 'manual':
        payload = json.loads(options.selection_file.read_text(encoding='utf-8'))
        return CaseSelection(validate_selection(payload, case.candidates))
    raise ValueError('Prepare mode does not select anatomical candidates.')


def create_mask(case: PreparedCase, selection: CaseSelection) -> np.ndarray:
    mask = segment(case.volume, case.components, case.candidates,
                   selection.selections, case.options.threshold)
    if not np.any(mask):
        raise ValueError('Selected candidates produced an empty mask.')
    return mask


def export_artifacts(case: PreparedCase, mask: np.ndarray) -> dict[str, Any]:
    output = case.options.output
    save_native_mask(case.volume, mask, output / 'maxillary_mask.nii.gz')
    overlay_preview(case.volume, mask, output / 'overlay.png')
    return export_meshes(case.volume, mask, output)


def _read_calibration(output):
    try:
        data = json.loads((Path(output) / 'calibration.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return {k: data.get(k) for k in ('chosen', 'changed', 'effective_intensity_offset', 'threshold', 'loaded_auto_offset')} \
        | dict(trials=len(data.get('trials') or []))


def build_report(case: PreparedCase, selection: CaseSelection,
                 mask: np.ndarray, meshes: dict[str, Any]) -> dict[str, Any]:
    """Assemble geometry, provenance and existing research-quality limitations."""
    options = case.options
    volume = case.volume
    provenance = selection.provenance
    audit = provenance.get('agent_workflow')
    agent_reviewed = options.mode == 'vlm' and isinstance(audit, dict)
    refinement = provenance.get('refinement_workflow')
    refinement_executed = options.mode == 'vlm' and isinstance(refinement, dict)
    changes = refinement.get('change_statistics', {}) if refinement_executed else {}
    refinement_applied = bool(refinement_executed and changes.get('total_changed_voxels', 0) > 0)
    warnings = [
        'Unreviewed research output; no ground-truth accuracy has been measured.',
        'Target is thresholded air space, not the full sinus cavity, mucosa, or fluid.',
        'Candidate generation can miss small, opacified or connected/abnormal sinuses.',
        'Agent review does not establish medical correctness or measured segmentation accuracy; human review remains required.',
    ]
    chosen = (_read_calibration(options.output) or {})
    if chosen.get('changed'):
        warnings.append(f"The calibration agent changed the run settings ({(chosen.get('chosen') or {}).get('reason')}): "
                        f"intensity offset {chosen.get('effective_intensity_offset'):+.0f}, air threshold {chosen.get('threshold'):.0f} HU.")
    if getattr(case.volume, 'auto_offset', 0):
        warnings.append(f'Intensity was calibrated automatically: {case.volume.auto_offset:+.0f} added because the file stores air near 0 instead of -1000 HU. Set the intensity offset in Settings to override.')
    if not agent_reviewed:
        warnings.append('This manual result has not undergone independent agent review.')
    if not refinement_executed:
        warnings.append('Local boundary and continuous-slice refinement agents were not run for this manual result.')
    for side, mesh in meshes.items():
        if mesh['touches_volume_boundary']:
            warnings.append(f'{side}: mask touches CT boundary; sinus may be truncated. STL is artificially capped there.')
    norms = volume.canonical.affine[:3, :3] / volume.spacing
    if not np.allclose(norms, np.eye(3), atol=.02):
        warnings.append('Oblique/sheared acquisition: views follow voxel axes; mesh uses full affine. Review side assignments.')
    digest = hashlib.sha256()
    with options.ct.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    voxel_ml = abs(np.linalg.det(volume.canonical.affine[:3, :3])) / 1000
    report = dict(
        status='unreviewed', timestamp_utc=datetime.now(timezone.utc).isoformat(),
        input_name=options.ct.name, input_sha256=digest.hexdigest(), mode=options.mode,
        vlm_called=options.mode == 'vlm', target='maxillary sinus aerated air space',
        maxillary_only=True, agent_reviewed=agent_reviewed,
        workflow=case.workflow.as_dict() if getattr(case, 'workflow', None) else None,
        logs=dict(events='logs/events.json', stream='logs/events.jsonl', run='logs/run.json',
                  api_calls='logs/api_calls', artifacts='artifacts.json'),
        refinement_executed=refinement_executed,
        refinement_applied=refinement_applied,
        refinement_workflow=({key: refinement.get(key) for key in
                              ('workflow', 'change_statistics', 'coverage', 'limitations')}
                             if refinement_executed else None),
        agent_review=({
            'workflow': audit.get('workflow'),
            'accepted_sides': [item['side'] for item in selection.selections],
            'rejected_sides': audit.get('rejected_sides', []),
            'confirmed_sides': audit.get('confirmed_sides', []),
            'flagged_sides': audit.get('flagged_sides', []),
            'decisions': audit.get('decisions', []),
            'review_sampling_mm': audit.get('review_sampling_mm'),
            'limitations': audit.get('limitations', []),
            'reviewer': {key: audit.get('reviewer_provenance', {}).get(key)
                         for key in ('provider', 'protocol', 'model', 'returned_model', 'response_id', 'usage')},
        } if agent_reviewed else None),
        api=({key: provenance.get(key) for key in
              ('provider', 'protocol', 'model', 'returned_model', 'response_id', 'usage')}
             if options.mode == 'vlm' else None),
        models=(case.models.summary() if options.mode == 'vlm' and getattr(case, 'models', None) else None),
        native_shape=list(volume.original.shape), canonical_shape=list(volume.data.shape),
        native_orientation=list(nib.aff2axcodes(volume.original.affine)),
        spacing_mm=volume.spacing.tolist(), native_affine=volume.original.affine.tolist(),
        mesh_coordinates='RAS world coordinates in millimetres; STL has no embedded units',
        threshold_working_intensity=options.threshold, opening_mm=options.opening_mm,
        candidate_method=options.candidate_method,
        physician_memory=getattr(case, 'doctor_memory', {}),
        user_instruction=options.user_instruction,
        candidate_count=len(case.candidates), intensity_offset=options.intensity_offset,
        intensity_rule='working intensity = NIfTI scaled intensity + offset; HU calibration must be checked independently',
        selections=selection.selections,
        completion=provenance.get('completion'),
        calibration=_read_calibration(options.output),
        ostium_gate=({k: (provenance.get('ostium_gate') or {}).get(k) for k in
                      ('removed_ml', 'decisions', 'openings_reviewed', 'api_called', 'failures', 'rule')}
                     if provenance.get('ostium_gate') else None),
        volumes_ml={side: round(float((mask == label).sum() * voxel_ml), 3)
                    for label, side in ((1, 'left'), (2, 'right'))},
        meshes=meshes, warnings=warnings,
        missing_sides=[side for side in ('left', 'right') if side not in meshes])
    if report['missing_sides']:
        warnings.append('No aerated maxillary lumen was found on: ' + ', '.join(report['missing_sides'])
                        + ' (no air candidate passed the anatomical gates; the sinus may be opacified).')
    if provenance.get('identifier_refused_by_provider'):
        warnings.append('The model provider refused to read the identifier images (content filter); both sides were placed by the anatomical prior.')
    for stage, note in (('lobe_pruning', 'lobe review'), ('refinement_workflow', 'boundary refinement')):
        if isinstance(provenance.get(stage), dict) and provenance[stage].get('refused_by_provider'):
            warnings.append(f'The model provider refused the {note} request (content filter); that step was skipped.')
    review = provenance.get('agent_workflow') if isinstance(provenance.get('agent_workflow'), dict) else {}
    if review.get('reviewer_refused_by_provider'):
        warnings.append('The model provider refused the final review request (content filter); the segmentation is kept and both sides are flagged for checking.')
    if provenance.get('identifier_answer_unusable'):
        warnings.append('The identifier gave no usable answer (' + str(provenance['identifier_answer_unusable'])[:120] + '); both sides were placed by the anatomical prior.')
    for item in selection.selections:
        if item.get('second_look') == 'changed':
            warnings.append(f"{item['side']}: the first reading chose candidate {item.get('first_choice')}; after a position check and a second look it was changed to {item['candidate_id']}.")
        elif item.get('second_look') == 'disagreement':
            warnings.append(f"{item['side']}: the identifier's choice does not match the expected position of the maxillary sinus, also after a second look. Check that this side shows the right cavity.")
    for item in (provenance.get('completion') or {}).get('filled', []):
        warnings.append(f"{item['side']}: selected by the anatomical prior (the identifier left it out) and trimmed; review this side.")
    for item in (audit or {}).get('flagged_sides', []) if isinstance(audit, dict) else []:
        warnings.append(f"{item['side']}: kept, but the reviewing agent did not confirm it ({', '.join(item.get('contamination') or []) or 'see reason'}); review this side.")
    return report


def check_laterality(case, selection, progress=None):
    """Deterministic gate: the patient-left choice must lie left of the right one."""
    by_id = {c['id']: c for c in case.candidates}
    chosen = {item['side']: by_id[item['candidate_id']] for item in selection.selections}
    if 'left' in chosen and 'right' in chosen:
        # RAS +x is patient right, so the right sinus must have the larger x.
        if chosen['left']['center_ras_mm'][0] >= chosen['right']['center_ras_mm'][0]:
            record_event('laterality_gate_failed', left=chosen['left']['id'], right=chosen['right']['id'])
            if progress:
                progress.update('abstained', '识别结果左右矛盾（所选左侧候选位于右侧候选的右边），已停止，未生成 mask。')
            raise ValueError('Identifier laterality is inconsistent with candidate positions; no mask generated.')


def _safe_metadata(value, secret: str = ''):
    """Redact echoed credentials before persisting model-controlled metadata."""
    journal = get_audit()
    if journal is not None:
        return journal.sanitize(value)
    if isinstance(value, str):
        return value.replace(secret, '[REDACTED]') if secret else value
    if isinstance(value, list):
        return [_safe_metadata(item, secret) for item in value]
    if isinstance(value, dict):
        sensitive = {'api_key', 'authorization', 'x-api-key', 'x-goog-api-key'}
        return {_safe_metadata(key, secret): ('[REDACTED]' if str(key).lower() in sensitive
                else _safe_metadata(item, secret)) for key, item in value.items()}
    return value


def _validate_reviewed_mask(case: PreparedCase, original: CaseSelection,
                            original_mask: np.ndarray, reviewed: CaseSelection,
                            reviewed_mask: np.ndarray) -> tuple[CaseSelection, np.ndarray]:
    """Enforce that a reviewer may remove original sides, never add anatomy."""
    if not isinstance(reviewed, CaseSelection):
        raise ValueError('Agent review did not return a valid case selection.')
    approved = validate_selection({'selections': reviewed.selections}, case.candidates)
    selected_pairs = {(item['side'], item['candidate_id']) for item in original.selections}
    if any((item['side'], item['candidate_id']) not in selected_pairs for item in approved):
        raise ValueError('Agent review attempted to approve a candidate that was not selected.')
    reviewed_mask = np.asarray(reviewed_mask)
    if reviewed_mask.shape != original_mask.shape or not np.isin(reviewed_mask, [0, 1, 2]).all():
        raise ValueError('Agent review returned a mask with invalid geometry or labels.')
    if np.any((reviewed_mask != 0) & (reviewed_mask != original_mask)):
        raise ValueError('Agent review attempted to add or relabel mask voxels.')
    labels = [1 if item['side'] == 'left' else 2 for item in approved]
    # Defense in depth: rejected labels cannot reach mask/model export even if an
    # adapter accidentally returns its original, unfiltered mask.
    filtered = np.where(np.isin(reviewed_mask, labels), reviewed_mask, 0).astype(np.uint8)
    if any(not np.any(filtered == label) for label in labels):
        raise ValueError('Agent review approved a side without any corresponding mask voxels.')
    return CaseSelection(approved, reviewed.provenance), filtered


def _validate_refinement_result(case: PreparedCase, original_selection: CaseSelection,
                                original_mask: np.ndarray, refined_selection: CaseSelection,
                                refined_mask: np.ndarray) -> tuple[CaseSelection, np.ndarray]:
    """Boundary agents may edit a bounded shell, never select another structure."""
    from .refinement_ops import validate_refined_mask

    if not isinstance(refined_selection, CaseSelection) or not isinstance(refined_selection.provenance, dict):
        raise ValueError('Refinement agents did not return a valid case selection.')
    selected = validate_selection({'selections': refined_selection.selections}, case.candidates)
    before = {(item['side'], item['candidate_id']) for item in original_selection.selections}
    after = {(item['side'], item['candidate_id']) for item in selected}
    if before != after:
        raise ValueError('Refinement agents must preserve all selected sides and candidate IDs.')
    refined_mask = np.asarray(refined_mask)
    if refined_mask.shape != original_mask.shape or not np.isin(refined_mask, [0, 1, 2]).all():
        raise ValueError('Refinement agents returned a mask with invalid geometry or labels.')
    allowed_labels = {1 if item['side'] == 'left' else 2 for item in selected}
    if any(label not in allowed_labels for label in np.unique(refined_mask) if label):
        raise ValueError('Refinement agents introduced an unselected patient side.')
    # Independent of the agent implementation: enforce the physical shell,
    # intensity, protected core, no side switching and total edit budget again.
    validate_refined_mask(case.volume, original_mask, refined_mask, threshold=case.options.threshold)
    if any(not np.any(refined_mask == label) for label in allowed_labels):
        raise ValueError('Refinement agents removed an entire selected side.')
    return CaseSelection(selected, refined_selection.provenance), refined_mask.astype(np.uint8)


class SegmentationService:
    """Execute one validated run, with durable phases and no hidden retries."""

    def run(self, options: RunOptions, progress_callback: ProgressCallback | None = None, *, api_config=None):
        from .workflow import load_workflow
        from .model_plan import resolve_models
        from .quality import runtime_info, write_artifact_manifest
        workflow = load_workflow(options.workflow_file)
        if options.mode == 'vlm':
            from .config import APIConfig, load_api_config, validate_api_config
            # Fail before CT access/output creation when local credentials are invalid.
            if api_config is None:
                api_config = load_api_config(options.config_file)
            elif not isinstance(api_config, APIConfig):
                raise ValueError('api_config must be a validated APIConfig.')
            else:
                api_config = validate_api_config(asdict(api_config))
        else:
            api_config = None
        # Freeze every role's configuration (identifier, refiners, reviewer) before
        # a paid request or CT processing, so editing a profile mid-run cannot
        # silently switch models. model_plan owns the precedence rules.
        models = (resolve_models(workflow, default_config=api_config, overrides=dict(options.role_models))
                  if api_config else None)
        configs = models.refinement_configs() if models else {}
        secrets = list(models.secrets) if models else []
        output = options.output
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError('Output directory is not empty. Choose a new directory to preserve prior results.')
        output.mkdir(parents=True, exist_ok=True)
        progress = RunProgress(output, progress_callback)
        journal = RunAudit(output, secrets=secrets, run_metadata=dict(
            process_id=os.getpid(),
            parameters=asdict(options), workflow=workflow.as_dict(), runtime=runtime_info(),
            api=({key: getattr(api_config,key,None) for key in ('provider','model','base_url','api_format','timeout')}
                 if api_config else None),
            models=models.summary() if models else None))
        with journal.activate():
            try:
                write_json(output / 'workflow.json', journal.sanitize(workflow.as_dict()))
                progress.update('queued')
                result = self._execute(options, progress, api_config, configs, workflow, journal, models)
                journal.finish('completed', report='report.json' if options.mode!='prepare' else None,
                               artifact_manifest='artifacts.json')
                write_artifact_manifest(output, 'completed')
                return result
            except BaseException as error:
                if progress.phase != 'abstained':
                    progress.update('failed')
                status = 'abstained' if progress.phase == 'abstained' else 'failed'
                journal.finish(status, error=error, artifact_manifest='artifacts.json')
                write_artifact_manifest(output, status)
                raise

    def _execute(self, options, progress, api_config, configs, workflow, journal, models=None):
        from .model_plan import IDENTIFIER, ANATOMY_REVIEW
        output = options.output
        with journal.stage('prepare_case'):
            case = prepare_case(options, progress, advisor_config=api_config if options.mode == 'vlm' and options.allow_upload else None)
            options = case.options
        case.workflow = workflow
        case.agent_configs = configs
        case.models = models
        identifier_config = models.for_role(IDENTIFIER) if models else api_config
        reviewer_config = models.for_role(ANATOMY_REVIEW) if models else api_config
        from .quality import inspect_input, inspect_export, sha256_file
        with journal.stage('input_quality'):
            case.input_quality = inspect_input(case)
            write_json(output / 'input_quality.json', case.input_quality)
            journal.event('input_quality_checked', result=case.input_quality)
        from .physician_memory import snapshot
        case.doctor_memory = snapshot(options.doctor_id, exclude_case=case.input_quality['input_sha256'])
        write_json(output / 'physician_memory_snapshot.json', case.doctor_memory)
        journal.event('physician_memory_frozen', snapshot=case.doctor_memory)
        if options.mode == 'prepare':
            write_json(output / 'selection_template.json', dict(selections=[],
                note='Fill candidate_id and side after reviewing candidate_views; empty means abstain.'))
            progress.update('completed', 'Candidate bundle prepared for review. No mask generated.')
            return dict(mode=options.mode, candidate_count=len(case.candidates), output=str(output.resolve()))
        progress.update('locating')
        with journal.stage('maxillary_identifier'):
            selection = select_candidates(case, identifier_config)
        secret = api_config.api_key if api_config is not None else ''
        selection = CaseSelection(_safe_metadata(selection.selections, secret),
                                  _safe_metadata(selection.provenance, secret))
        if options.mode == 'vlm':
            selection = _second_look(case, selection, api_config, journal)
            # Completeness guarantee: a side the identifier left out (usually a
            # candidate with a small nasal/ethmoid leak) is filled by the anatomical
            # prior and trimmed by the later stages instead of being lost.
            from .completion import complete_selection
            completed, completion = complete_selection(case.volume, case.candidates, selection.selections)
            selection = CaseSelection(completed, dict(selection.provenance, completion=completion))
            journal.event('selection_completed', audit=completion)
        write_json(output / 'selection.json', dict(
            selections=selection.selections, provenance=selection.provenance))
        journal.event('selection_validated', selections=selection.selections, provenance=selection.provenance)
        if not selection.selections:
            progress.update('abstained')
            raise ValueError('No candidate selected; review candidate views or use manual mode. No mask generated.')
        check_laterality(case, selection, progress)
        progress.update('segmenting')
        with journal.stage('coarse_segmentation'):
            mask = create_mask(case, selection)
            journal.event('coarse_mask_created', shape=mask.shape,
                voxels_by_label={str(label):int(np.count_nonzero(mask==label)) for label in (1,2)})
        from .lobe_review import prune_lobes
        from .model_plan import LOBE_REVIEW
        progress.update('lobe_pruning')
        with journal.stage('lobe_pruning'):
            before = mask
            try:
                mask, lobe_audit = prune_lobes(case, selection, mask,
                                               (models.for_role(LOBE_REVIEW) if models else api_config)
                                               if options.mode == 'vlm' else None)
            except Exception as error:
                from .api_clients import provider_refused
                if not provider_refused(error):
                    raise
                mask, lobe_audit = before, dict(skipped=True, refused_by_provider=str(error)[:200])
            if lobe_audit is not None:
                if np.any((mask != 0) & (mask != before)) or any(not np.any(mask == l) for l in np.unique(before) if l):
                    raise ValueError('Lobe pruning must be subtractive and keep every selected side.')
                selection.provenance['lobe_pruning'] = lobe_audit
                journal.event('lobe_pruning_validated', audit=lobe_audit)
        from .ostium_agents import gate_ostia
        progress.update('ostium_gate')
        with journal.stage('ostium_gate'):
            before = mask
            mask, gate_audit = gate_ostia(case, selection, mask,
                                          (models.for_role(LOBE_REVIEW) if models else api_config)
                                          if options.mode == 'vlm' else None)
            if np.any((mask != 0) & (mask != before)) or any(not np.any(mask == l) for l in np.unique(before) if l):
                raise ValueError('The ostium gate must be subtractive and keep every selected side.')
            gate_audit = _safe_metadata(gate_audit, api_config.api_key if api_config is not None else '')
            selection.provenance['ostium_gate'] = gate_audit
            journal.event('ostium_gate_validated', audit=gate_audit)
        if options.mode == 'vlm':
            from .refinement_agents import refine_maxillary_mask
            from .sinus_agents import review_maxillary_mask
            def run_refinement(selection, mask, reason):
                """Boundary + slice-coordination agents (about four model calls)."""
                progress.update('boundary_refining')
                initial_selection = CaseSelection([dict(item) for item in selection.selections],
                                                  selection.provenance)
                def observe_refinement(event):
                    phase = event.get('phase')
                    if phase not in ('boundary_refining', 'slice_coordinating'):
                        raise ValueError('Refinement agents reported an invalid run phase.')
                    if progress.phase != phase:
                        # Phase messages are fixed; never persist service-supplied text.
                        progress.update(phase)
                with journal.stage('refinement_workflow'):
                    try:
                        refined, refined_mask, refinement_audit = refine_maxillary_mask(
                            case, selection, mask.copy(), api_config, progress_callback=observe_refinement)
                    except Exception as error:
                        from .api_clients import provider_refused
                        if not provider_refused(error):
                            raise
                        skipped = dict(workflow='boundary_refinement', skipped=True, refused_by_provider=str(error)[:200],
                                       triggered_by=reason, change_statistics={})
                        selection.provenance['refinement_workflow'] = skipped
                        write_json(output / 'refinement_audit.json', skipped)
                        journal.event('refinement_refused_by_provider')
                        return selection, mask
                if not isinstance(refinement_audit, dict):
                    raise ValueError('Refinement agents did not return an audit record.')
                selection, mask = _validate_refinement_result(case, initial_selection, mask, refined, refined_mask)
                selection = CaseSelection(_safe_metadata(selection.selections, secret),
                                          _safe_metadata(selection.provenance, secret))
                refinement_audit = _safe_metadata(refinement_audit, secret)
                selection.provenance['refinement_workflow'] = refinement_audit
                write_json(output / 'refinement_audit.json', refinement_audit)
                journal.event('refinement_validated', audit=refinement_audit)
                write_json(output / 'selection.json', dict(
                    selections=selection.selections, provenance=selection.provenance))
                selection.provenance['refinement_workflow']['triggered_by'] = reason
                return selection, mask

            # The boundary agents are an ESCALATION, not a fixed step: on the benchmark they changed
            # almost nothing while costing half of the model calls. They run when an earlier stage
            # reports doubt, or later when the reviewer flags a side.
            doubt = refinement_reasons(selection)
            refined_already = False
            if REFINEMENT_POLICY == 'always' or (REFINEMENT_POLICY == 'on_demand' and doubt):
                selection, mask = run_refinement(selection, mask, doubt or ['policy: always'])
                refined_already = True
            else:
                skipped = dict(workflow='boundary_refinement', skipped=True, policy=REFINEMENT_POLICY,
                               reason='no earlier stage reported doubt', change_statistics={})
                selection.provenance['refinement_workflow'] = skipped
                write_json(output / 'refinement_audit.json', skipped)
                journal.event('refinement_skipped', policy=REFINEMENT_POLICY)
            progress.update('reviewing')
            initial_selection = CaseSelection([dict(item) for item in selection.selections],
                                              selection.provenance)
            with journal.stage('final_anatomy_review'):
                approved, reviewed_mask, audit = review_maxillary_mask(case, selection, mask.copy(), reviewer_config)
            if not isinstance(audit, dict):
                raise ValueError('Agent review did not return an audit record.')
            selection, mask = _validate_reviewed_mask(case, initial_selection, mask, approved, reviewed_mask)
            selection = CaseSelection(_safe_metadata(selection.selections, secret),
                                      _safe_metadata(selection.provenance, secret))
            audit = _safe_metadata(audit, secret)
            selection.provenance['agent_workflow'] = audit
            write_json(output / 'selection.json', dict(
                selections=selection.selections, provenance=selection.provenance))
            write_json(output / 'agent_audit.json', audit)
            journal.event('anatomy_review_validated', audit=audit)
            flagged = [item.get('side') for item in audit.get('flagged_sides') or []]
            if flagged and not refined_already and REFINEMENT_POLICY == 'on_demand' and selection.selections and np.any(mask):
                selection, mask = run_refinement(selection, mask, ['reviewer flagged: ' + ', '.join(map(str, flagged))])
                selection.provenance['agent_workflow'] = audit
                write_json(output / 'selection.json', dict(
                    selections=selection.selections, provenance=selection.provenance))
            if not selection.selections or not np.any(mask):
                progress.update('abstained', '独立复核未认可任何上颌窦候选，本次未生成 mask 或三维模型。')
                raise ValueError('Independent maxillary review rejected all selected candidates. No mask generated.')
        progress.update('exporting')
        with journal.stage('export'):
            if sha256_file(options.ct) != case.input_quality['input_sha256']:
                raise ValueError('Input CT changed during processing; final export stopped.')
            staging=output/'_unapproved_export'
            staging.mkdir()
            export_case=replace(case,options=replace(options,output=staging))
            meshes = export_artifacts(export_case, mask)
            quality = inspect_export(export_case, mask, meshes)
            write_json(staging / 'export_quality.json', quality)
            journal.event('export_quality_checked', result=quality)
            report = journal.sanitize(build_report(case, selection, mask, meshes))
            write_json(staging / 'report.json', report)
            # Publish only after all geometry checks pass. Report is the final
            # file moved; incomplete export proposals stay under staging.
            for path in sorted(staging.iterdir(),key=lambda path:path.name=='report.json'):
                path.replace(output/path.name)
            staging.rmdir()
        progress.update('completed')
        return report
