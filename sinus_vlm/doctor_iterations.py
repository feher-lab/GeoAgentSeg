"""Human-confirmed boundary revisions and structured memory, entirely local.

Original automatic results are immutable. Every edit is a separate research
revision; commercial anatomy review is NOT silently inherited by that revision.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from functools import wraps
import json
from pathlib import Path
import shutil
from uuid import uuid4

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw

from .core import load_volume, save_native_mask
from .jobs import write_json
from .physician_memory import CONTEXTS, record_choice, retract_choice, snapshot, validate_doctor_id
from .quality import sha256_file
from .refinement_ops import OPTIONS, apply_edits, validate_refined_mask
from .visuals import overlay_preview
from .local_lock import local_lock
from .audit import RunAudit
from .quality import write_artifact_manifest


def _audited(operation):
    def decorate(function):
        @wraps(function)
        def wrapped(directory, *args, **kwargs):
            logs = Path(directory).resolve() / 'doctor_iterations' / 'operations' / (operation+'_'+uuid4().hex)
            logs.mkdir(parents=True)
            journal = RunAudit(logs, run_metadata=dict(operation=operation, api_requests=0))
            with journal.activate():
                try:
                    with journal.stage(operation):
                        result = function(directory, *args, **kwargs)
                    journal.event('local_operation_completed', result=result)
                    journal.finish('completed')
                    write_artifact_manifest(logs, 'completed')
                    return result
                except Exception as error:
                    journal.finish('failed', error=error)
                    write_artifact_manifest(logs, 'failed')
                    raise
        return wrapped
    return decorate


def _json(path):
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('修改记录格式无效。')
    return value


def _array_hash(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _mask(volume, path):
    image = nib.as_closest_canonical(nib.load(str(path)))
    if (image.shape != volume.data.shape or image.header.get_xyzt_units()[0] != 'mm'
            or not np.allclose(image.affine, volume.canonical.affine, rtol=0, atol=1e-5)):
        raise ValueError('修改 mask 与 CT 的空间不一致。')
    values = np.asanyarray(image.dataobj)
    if not np.isin(values, (0, 1, 2)).all():
        raise ValueError('修改 mask 含无效标签。')
    return np.array(values, dtype=np.uint8, order='C', copy=True)


def _root(directory, doctor_id):
    return Path(directory).resolve() / 'doctor_iterations' / validate_doctor_id(doctor_id)


@contextmanager
def _lock(root):
    with local_lock(root / '.revision.lock'):
        yield


def _revision_mask(root, revision_id, baseline_path):
    if revision_id == 'baseline':
        return baseline_path
    if not isinstance(revision_id, str) or not revision_id.startswith('rev_') or len(revision_id) != 36:
        raise ValueError('修改版本编号无效。')
    try:
        int(revision_id[4:], 16)
    except ValueError:
        raise ValueError('修改版本编号无效。') from None
    return root / 'revisions' / revision_id / 'mask.nii.gz'


def _load(directory, ct_path, doctor_id, intensity_offset):
    directory = Path(directory).resolve()
    status = directory / 'status.json'
    if status.exists() and _json(status).get('status') != 'completed':
        raise ValueError('仅可修改已经成功完成的分割结果。')
    baseline_path = directory / 'maxillary_mask.nii.gz'
    if not baseline_path.is_file():
        raise ValueError('没有可修改的基础 mask。')
    ct_hash = sha256_file(ct_path)
    quality = directory / 'input_quality.json'
    if quality.exists() and _json(quality).get('input_sha256') != ct_hash:
        raise ValueError('CT 与原始分割记录不一致。')
    report_path = directory / 'report.json'
    report = _json(report_path) if report_path.exists() else {}
    if 'intensity_offset' in report and report['intensity_offset'] != intensity_offset:
        raise ValueError('强度偏移与原始分割记录不一致。')
    threshold = float(report.get('threshold_working_intensity', -300))
    volume = load_volume(ct_path, intensity_offset)
    baseline = _mask(volume, baseline_path)
    root = _root(directory, doctor_id)
    baseline_hash = _array_hash(baseline)
    state_path = root / 'session.json'
    state = _json(state_path) if state_path.exists() else dict(
        version=0, current_revision_id='baseline', case_sha256=ct_hash,
        baseline_mask_sha256=baseline_hash, target_id='maxillary_sinus_aerated_air_space_v1')
    if state['case_sha256'] != ct_hash or state['baseline_mask_sha256'] != baseline_hash:
        raise ValueError('病例或基础 mask 已改变，不能继续覆盖原迭代记录。')
    current = _mask(volume, _revision_mask(root, state['current_revision_id'], baseline_path))
    validate_refined_mask(volume, baseline, current, threshold=threshold)
    return volume, baseline, current, root, state, threshold


def current_revision(directory, doctor_id):
    root = _root(directory, doctor_id)
    state_path = root / 'session.json'
    if not state_path.exists():
        return dict(current_revision_id='baseline', version=0)
    state = _json(state_path)
    path = _revision_mask(root, state['current_revision_id'], Path(directory) / 'maxillary_mask.nii.gz')
    return dict(state, mask_path=str(path), revision_dir=str(path.parent))


def _local_preview(volume, before, after, path, z_start, z_end, plane='axial'):
    from .refinement_agents import _roi_image
    coords = np.argwhere(before != after)
    if not len(coords):
        coords = np.argwhere(before != 0)
    at = tuple(coords.T)
    labels = np.where(before[at] != 0, before[at], after[at])
    # Focus one patient side; averaging bilateral edits can place the sagittal
    # view in the nasal septum and hide every sinus contour.
    focus = max((1, 2), key=lambda label: int(np.count_nonzero(labels == label)))
    coords = coords[labels == focus]
    low = np.maximum(0, coords.min(axis=0) - np.ceil(4 / volume.spacing).astype(int))
    high = np.minimum(before.shape, coords.max(axis=0) + np.ceil(4 / volume.spacing).astype(int) + 1)
    centroid = coords.mean(axis=0)
    center = coords[np.argmin(np.sum((coords - centroid) ** 2, axis=1))].copy()
    axis_of_edit = 1 if plane == 'coronal' else 2
    center[axis_of_edit] = int(np.clip(center[axis_of_edit], z_start, z_end))
    delta = np.zeros(before.shape, np.uint8)
    delta[(before == 0) & (after != 0)] = 1
    delta[(before != 0) & (after == 0)] = 2
    canvas = Image.new('RGB', (1024, 930), (15, 22, 32))
    draw = ImageDraw.Draw(canvas)
    for column, title in enumerate(('CT', 'Current', 'Proposal', 'DELTA: cyan ADD / orange REMOVE')):
        draw.text((column * 256 + 4, 4), title, fill='white')
    for row, axis in enumerate((1, 2, 0)):   # coronal first
        draw.text((4, 28 + row * 300), f'patient {"LEFT" if focus == 1 else "RIGHT"} | {("Sagittal x", "Coronal y", "Axial z")[axis]}={center[axis]} | edit {plane} {z_start}..{z_end} inclusive', fill='white')
        for column, labels in enumerate((None, before, after, delta)):
            canvas.paste(_roi_image(volume, labels, axis, int(center[axis]), low, high, (256, 270)),
                         (column * 256, 52 + row * 300))
    canvas.save(path)


@_audited('boundary_preview')
def prepare_iteration(directory, ct_path, doctor_id, *, side, option, z_start, z_end,
                      context='general', intensity_offset=0, memory_root=None,
                      expected_revision_id=None, expected_session_version=None, plane='axial'):
    """Persist a preview only. Does not update preferences or the current mask.

    z_start/z_end are the inclusive slice range on ``plane`` (coronal y or axial z)."""
    if plane not in ('coronal', 'axial'):
        raise ValueError('修改平面必须是冠状位或轴位。')
    if context not in CONTEXTS or option not in OPTIONS:
        raise ValueError('请选择有效的边界备选与解剖情境。')
    root = _root(directory, doctor_id)
    with _lock(root):
        volume, anchor, current, root, state, threshold = _load(directory, ct_path, doctor_id, intensity_offset)
        if ((expected_revision_id is not None and expected_revision_id != state['current_revision_id'])
                or (expected_session_version is not None and expected_session_version != state['version'])):
            raise ValueError('模型解释期间当前版本已改变，请重新提交指令。')
        memory = snapshot(doctor_id, exclude_case=state['case_sha256'], root=memory_root)
        bias = memory['contexts'][context]['boundary_bias']
        edits = [dict(side=side, option=option, plane=plane, start=z_start, end=z_end,
                      reason='Structured physician boundary preview.')]
        candidate, execution = apply_edits(volume, current, edits, anchor, threshold=threshold, style_bias=bias)
        if any(e['status'] == 'rejected' for e in execution):
            raise ValueError(execution[0].get('rejection_reason', '修改未通过约束。'))
        ident = 'rev_' + uuid4().hex
        folder = root / 'proposals' / ident
        folder.mkdir(parents=True)
        save_native_mask(volume, candidate, folder / 'mask.nii.gz')
        overlay_preview(volume, current, folder / 'before.png')
        overlay_preview(volume, candidate, folder / 'after.png')
        _local_preview(volume, current, candidate, folder / 'local_difference.png', z_start, z_end, plane)
        record = dict(proposal_id=ident, status='awaiting_human_confirmation', doctor_id=doctor_id,
            case_sha256=state['case_sha256'], baseline_mask_sha256=state['baseline_mask_sha256'],
            parent_revision_id=state['current_revision_id'], parent_mask_sha256=_array_hash(current),
            expected_session_version=state['version'], mask_sha256=_array_hash(candidate),
            side=side, option=option, plane=plane, start=z_start, end=z_end, interval='inclusive_canonical',
            **(dict(z_start=z_start, z_end=z_end, z_interval='inclusive_canonical') if plane == 'axial' else {}),
            context=context, intensity_offset=intensity_offset, threshold=threshold,
            changed_voxels=int(np.count_nonzero(current != candidate)), execution=execution,
            memory_snapshot=memory, context_style_bias=bias,
            preview_sha256={name: sha256_file(folder / name) for name in
                            ('before.png', 'after.png', 'local_difference.png')},
            created_utc=datetime.now(timezone.utc).isoformat(),
            limitation='Local constrained boundary proposal; not re-reviewed by commercial anatomy agent.')
        write_json(folder / 'proposal.json', record)
        return dict(record, proposal_token=sha256_file(folder / 'proposal.json'),
                    preview_before=str(folder / 'before.png'), preview_after=str(folder / 'after.png'),
                    preview_difference=str(folder / 'local_difference.png'))


@_audited('human_confirmed_commit')
def commit_iteration(directory, ct_path, doctor_id, proposal_id, proposal_token, *,
                     confirmed=False, intensity_offset=0, memory_root=None):
    """Confirm a specific preview by hash; stale/different cases cannot commit."""
    if confirmed is not True:
        raise ValueError('请先检查预览并明确确认修改。')
    root = _root(directory, doctor_id)
    # Reuse strict generated-revision identifier validation before constructing paths.
    _revision_mask(root, proposal_id, Path(directory) / 'maxillary_mask.nii.gz')
    if proposal_id == 'baseline':
        raise ValueError('基础结果不是待确认提案。')
    with _lock(root):
        folder = root / 'proposals' / proposal_id
        if sha256_file(folder / 'proposal.json') != proposal_token:
            raise ValueError('提案在预览后已改变，请重新生成并确认。')
        proposal = _json(folder / 'proposal.json')
        if any(sha256_file(folder / name) != digest for name, digest in proposal['preview_sha256'].items()):
            raise ValueError('预览图在确认前已改变，请重新预览。')
        volume, anchor, current, root, state, threshold = _load(directory, ct_path, doctor_id, intensity_offset)
        if state['current_revision_id'] == proposal_id:
            return _json(root / 'revisions' / proposal_id / 'revision.json')
        if (proposal['doctor_id'] != doctor_id or proposal['case_sha256'] != state['case_sha256']
                or proposal['baseline_mask_sha256'] != state['baseline_mask_sha256']
                or proposal['parent_revision_id'] != state['current_revision_id']
                or proposal['expected_session_version'] != state['version']
                or proposal['parent_mask_sha256'] != _array_hash(current)
                or proposal['intensity_offset'] != intensity_offset or proposal['threshold'] != threshold):
            raise ValueError('预览已过期或来源不一致；请基于当前版本重新预览。')
        candidate = _mask(volume, folder / 'mask.nii.gz')
        if _array_hash(candidate) != proposal['mask_sha256']:
            raise ValueError('预览 mask 已改变，不能提交。')
        validate_refined_mask(volume, anchor, candidate, threshold=threshold)
        destination = root / 'revisions' / proposal_id
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / 'mask.nii.gz', destination / 'mask.nii.gz')
        revision = dict(proposal, status='human_confirmed_research_revision',
            confirmation_sha256=proposal_token, locally_validated=True,
            commercial_anatomy_review='not_rerun',
            confirmed_utc=datetime.now(timezone.utc).isoformat(),
            feedback_event_id='feedback_'+proposal_id[4:])
        write_json(destination / 'revision.json', revision)
        # Idempotent memory append allows recovery if interrupted before pointer update.
        record_choice(doctor_id, case_sha256=state['case_sha256'], context=proposal['context'],
            choice=proposal['option'], confirmation_sha256=proposal_token,
            event_id=revision['feedback_event_id'], source='human', root=memory_root)
        write_json(root / 'session.json', dict(state, version=state['version']+1,
            current_revision_id=proposal_id, updated_utc=revision['confirmed_utc']))
        return revision


@_audited('human_confirmed_undo')
def undo_iteration(directory, ct_path, doctor_id, *, expected_revision_id, confirmed=False,
                   intensity_offset=0, memory_root=None):
    """Preserve the undone files and withdraw its vote; append an inverse event."""
    if confirmed is not True:
        raise ValueError('撤销需要明确确认。')
    root = _root(directory, doctor_id)
    with _lock(root):
        volume, anchor, _, root, state, threshold = _load(directory, ct_path, doctor_id, intensity_offset)
        ident = state['current_revision_id']
        if ident == 'baseline' or ident != expected_revision_id:
            raise ValueError('当前版本已改变或没有可撤销的修改。')
        record = _json(root / 'revisions' / ident / 'revision.json')
        parent_id = record['parent_revision_id']
        parent = _mask(volume, _revision_mask(root, parent_id, Path(directory) / 'maxillary_mask.nii.gz'))
        if _array_hash(parent) != record['parent_mask_sha256']:
            raise ValueError('父版本已改变，不能撤销。')
        validate_refined_mask(volume, anchor, parent, threshold=threshold)
        retract_choice(doctor_id, record['feedback_event_id'], root=memory_root)
        event = dict(type='revision_reverted', reverted_revision_id=ident, restored_revision_id=parent_id,
                     new_session_version=state['version']+1, timestamp_utc=datetime.now(timezone.utc).isoformat())
        write_json(root / 'events' / f'{state["version"]+1:08d}_revert.json', event)
        write_json(root / 'session.json', dict(state, version=state['version']+1,
            current_revision_id=parent_id, updated_utc=event['timestamp_utc']))
    from .llm_report import refresh_quietly
    refresh_quietly(directory, doctor_id)
    return event


@_audited('revision_mesh_export')
def build_revision_model(directory, doctor_id, ct_path=None):
    """Explicit local 3D export for a confirmed research revision."""
    from .visuals import export_meshes
    root = _root(directory, doctor_id)
    with _lock(root):
        state = current_revision(directory, doctor_id)
        if state['current_revision_id'] == 'baseline':
            raise ValueError('请先确认一个边界修改版本。')
        destination = Path(state['revision_dir'])
        record = _json(destination / 'revision.json')
        quality_path = Path(directory) / 'input_quality.json'
        quality = _json(quality_path) if quality_path.exists() else {}
        ct_path = ct_path or quality.get('input_path')
        if not ct_path:
            raise ValueError('缺少原始 CT 路径记录，请从界面以明确 CT 路径生成模型。')
        volume, _, mask, _, _, _ = _load(directory, ct_path, doctor_id, record['intensity_offset'])
        if _array_hash(mask) != record['mask_sha256']:
            raise ValueError('当前修改 mask 已改变，不能生成模型。')
        staging = destination / ('mesh_' + uuid4().hex)
        staging.mkdir()
        meshes = export_meshes(volume, mask, staging)
        for path in staging.iterdir():
            path.replace(destination / path.name)
        staging.rmdir()
        write_json(destination / 'mesh_export.json', dict(status='research_revision_not_api_rereviewed',
                   revision_id=state['current_revision_id'], meshes=meshes))
        return destination
