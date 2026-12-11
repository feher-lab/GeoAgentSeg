"""Workstation: the 3D reconstruction (light box) and the case conversation.

All results are given by the assistant in clinical language inside the
conversation; the physician can ask follow-up questions or describe boundary
changes in free text. Instruction understanding, reporting and Q&A run in the
LangGraph assistant (sinus_vlm.assistant); every edit is previewed in 3D and
needs an explicit "Apply change".
"""
from html import escape
from pathlib import Path
import json
from uuid import uuid4
from datetime import datetime
import re
import time

import streamlit as st

from .. import local_interface
from ..jobs import JobRequest, launch_job, list_jobs, read_job, TERMINAL, PROJECT_ROOT
from ..readiness import assess_readiness
from ..physician_memory import validate_doctor_id
from ..conversation import read_turns
from ..doctor_iterations import current_revision
from .file_picker import select_local_file
from . import brand
from .theme import ADDED_COLOR, LEFT_COLOR, REMOVED_COLOR, RIGHT_COLOR, apply_theme, hero, tag
from .view3d import CAMERAS, render_3d

DEFAULT_INSTRUCTION = ('Segment the left and right maxillary sinus air spaces, check the boundaries carefully, '
                       'and build the mask and 3D model.')
START_WORDS = re.compile(r'^\s*(start|start segmentation|go|run|segment|begin|开始|开始分割|分割)\s*[.!。！]?\s*$', re.I)
SEGMENT_WORDS = re.compile(r'\b(segment(ation)?|sinus(es)?|maxillary|antrum|delineate|contour|outline)\b|分割|上颌窦|窦腔|勾画|标注', re.I)
CJK = re.compile(r'[一-鿿]')
PHASES = {'queued': 'Waiting to start', 'loading': 'Reading the CT', 'proposing': 'Finding air-filled spaces',
          'locating': 'Identifying the maxillary sinuses', 'segmenting': 'Building the mask',
          'lobe_pruning': 'Removing air beyond the ostium', 'ostium_gate': 'Placing the sinus–nasal boundary at the ostium', 'boundary_refining': 'Refining the boundary',
          'slice_coordinating': 'Checking every coronal slice', 'reviewing': 'Independent anatomy review',
          'exporting': 'Building the 3D model'}
TURN_TAGS = {'committed': ('Applied', 'ok'), 'discarded': ('Discarded', 'idle'), 'awaiting_confirmation': ('Preview', 'run'),
             'failed': ('Not applied', 'bad')}
AVATAR = brand.LOGO
SENDERS = {'report': 'Clinical summary', 'guide': 'Guide', 'files': 'Files', 'proposal': 'Boundary change',
           'web': 'Web search', 'script': 'Script result'}


# ----------------------------------------------------------------- session state
def _new_case():
    if st.session_state.get('workspace_ct_path'):
        _record(st.session_state.get('operator'), 'case_opened', ct=Path(str(st.session_state.workspace_ct_path)).name)
    for name in ('interaction_current_job', 'chat_notice', 'outbox', 'thread'):
        st.session_state.pop(name, None)


def _models():
    """All model JSON files in the ``models`` folder (and the one in use, if it lives elsewhere)."""
    local_interface.adopt_previous_model()
    return local_interface.list_models(extra=[st.session_state.get('interface_config_path') or ''])


def _use_model(path):
    """Validate the chosen JSON (this reads its key file) and make it the model for everyone."""
    info = local_interface.api_file_status(path, strict=True, check_key=True)
    if not info['ready']:
        st.session_state.model_error = f"{Path(str(path)).name}: {info['message']}"
        return False
    changed = st.session_state.get('interface_config_path') != info['path']
    st.session_state.interface_config_path = info['path']
    st.session_state.pop('model_error', None)
    if changed:
        try:
            local_interface.save_settings(info['path'], st.session_state.get('operator') or 'user')
        except (OSError, ValueError):
            pass
        _record(st.session_state.get('operator'), 'model_changed',
                        model=info['model'], provider=info['provider'], file=Path(info['path']).name)
    return True


def _on_model_switch():
    wanted = st.session_state.get('model_switch')
    if wanted:
        _use_model(wanted)


def _on_model_path():
    text = st.session_state.get('model_path', '')
    if text.strip():
        from .file_picker import clean_path
        if _use_model(clean_path(text)):
            st.session_state.model_path = ''


def _model_path_field():
    """Optional: a model JSON kept anywhere else on this computer."""
    st.text_input('Model JSON path', key='model_path', label_visibility='collapsed', on_change=_on_model_path,
                  placeholder='Or paste the path of a model JSON kept elsewhere')


def _model_problems(rows):
    """Say plainly why a file in the models folder is not usable."""
    for row in rows:
        if not row['ready']:
            st.caption(f"⚠ {row['name']}: {row['message']}")


@st.cache_data(ttl=20, show_spinner=False)
def _project_images(root, extensions):
    from .file_picker import find_images
    return find_images(root, extensions)


def _on_project_ct():
    chosen = st.session_state.get('project_ct')
    if chosen and chosen != st.session_state.get('workspace_ct_path'):
        st.session_state.workspace_ct_path = chosen
        _new_case()


def _consent_changed():
    _record(st.session_state.get('operator'),
                    'consent_given' if st.session_state.get('interaction_upload') else 'consent_withdrawn')


def _settings_changed(values):
    """Record a settings change once, when a value differs from the last recorded one."""
    previous = st.session_state.get('recorded_settings')
    if previous is not None and previous != values:
        _record(st.session_state.get('operator'), 'settings_changed',
                        **{k: v for k, v in values.items() if previous.get(k) != v})
    st.session_state.recorded_settings = values


def _queue_pill():
    value = st.session_state.get('suggestion_pill')
    if value:
        st.session_state.outbox = value
        st.session_state.suggestion_pill = None


def _record(user, action, **details):
    """Write one operation to the operation records."""
    from .. import oplog
    oplog.log(action, user=user, **details)


def _operator():
    """Who is working: a name kept in the local settings (no accounts, no password)."""
    if 'operator' not in st.session_state:
        try:
            st.session_state.operator = local_interface.load_settings(discover_default=False).get('doctor_id') or 'user'
        except ValueError:
            st.session_state.operator = 'user'
        _record(st.session_state.operator, 'session_opened')
    return dict(username=st.session_state.operator)


def _rename_operator():
    wanted = str(st.session_state.get('operator_field', '')).strip()
    try:
        validate_doctor_id(wanted)
    except ValueError:
        st.session_state.operator_error = 'Use letters, digits, “_” or “-”, starting with a letter.'
        return
    st.session_state.pop('operator_error', None)
    if wanted != st.session_state.get('operator'):
        _record(st.session_state.get('operator'), 'name_changed', new_name=wanted)
        st.session_state.operator = wanted
        try:
            local_interface.save_settings(st.session_state.get('interface_config_path') or local_interface.config.DEFAULT_CONFIG, wanted)
        except (OSError, ValueError):
            pass


def _configuration_gate(user):
    """Models are the JSON files in the ``models`` folder. Nothing to browse, nothing to configure."""
    rows = _models()
    ready = [r for r in rows if r['ready']]
    active = st.session_state.get('interface_config_path')
    if active and any(r['path'] == active for r in ready):
        return next(r for r in ready if r['path'] == active)
    try:
        last = local_interface.load_settings(discover_default=False).get('api_config_file')
    except ValueError:
        last = None
    for row in sorted(ready, key=lambda r: r['path'] != str(last)):      # the one used last, else the first by name
        if _use_model(row['path']):
            return dict(row, **local_interface.api_file_status(row['path'], strict=True))
    _, middle, _ = st.columns([1, 1.5, 1])
    with middle:
        hero('Add a model', 'Put a model JSON file in the “models” folder of the project. '
                            'Copy one from models/templates and fill in the model ID.')
        st.code(str(local_interface.config.MODELS_DIR), language=None)
        if st.session_state.get('model_error'):
            st.error(st.session_state.model_error)
        _model_problems(rows)
        _model_path_field()
        if st.button('Check again', type='primary'):
            st.rerun()
    return None


# ------------------------------------------------------------------- sidebar
def _settings(info, user):
    with st.sidebar:
        st.html(f'<div class="side-brand"><img src="{brand.LOGO}" alt=""><div><b>SinusSegAgent</b>'
                '<span>Maxillary sinus segmentation</span></div></div>')
        st.html(f'<div class="side-user"><img src="{brand.user_avatar(user["username"])}" alt=""><div>'
                f'<b>{escape(user["username"])}</b><span>Your messages and records use this name</span></div></div>')
        with st.popover('Name and picture', width='stretch'):
            st.text_input('Your name', value=user['username'], key='operator_field', on_change=_rename_operator, max_chars=64)
            if st.session_state.get('operator_error'):
                st.error(st.session_state.operator_error)
            st.caption('Picture shown next to your messages (PNG or JPG; it stays on this computer).')
            upload = st.file_uploader('Picture', type=['png', 'jpg', 'jpeg'], key='avatar_upload', label_visibility='collapsed')
            if upload is not None and st.session_state.get('avatar_saved') != upload.file_id:
                try:
                    brand.save_avatar(user['username'], upload.getvalue())
                    st.session_state.avatar_saved = upload.file_id
                    _record(user['username'], 'avatar_changed')
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))
            if brand.avatar_path(user['username']).is_file() and st.button('Use my initials instead', width='stretch'):
                brand.remove_avatar(user['username'])
                _record(user['username'], 'avatar_removed')
                st.rerun()
        st.markdown('#### Case')
        data = next((d for d in (PROJECT_ROOT / 'NasalSeg' / 'images', PROJECT_ROOT.parent / 'NasalSeg' / 'images')
                     if d.is_dir()), PROJECT_ROOT.parent)
        extensions = ('.nii', '.nii.gz', '.nrrd')
        found = _project_images(str(PROJECT_ROOT), extensions)
        if found:
            # Every CT anywhere in the project folder, in one list.
            current = st.session_state.get('workspace_ct_path') or None
            st.session_state.project_ct = current if current in found else None
            st.selectbox('CT in the project folder', found, index=None, key='project_ct', on_change=_on_project_ct,
                         format_func=lambda p: str(Path(p).relative_to(PROJECT_ROOT)),
                         placeholder=f'Choose from {len(found)} CT files in the project', label_visibility='collapsed')
        ct = select_local_file('Choose CT', key='workspace_ct_path', extensions=extensions,
                               initial_dir=data, on_change=_new_case)
        st.markdown('#### Model')
        rows = _models()
        usable = [r for r in rows if r['ready']]
        if len(usable) > 1:
            paths = [r['path'] for r in usable]
            labels = {r['path']: f"{r['model']} ({r['name']})" for r in usable}
            st.radio('Model', paths, index=paths.index(info['path']) if info['path'] in paths else 0,
                     format_func=labels.get, key='model_switch', on_change=_on_model_switch, label_visibility='collapsed')
        else:
            st.caption(f"{info['model']} · {info['provider']} · {Path(info['path']).name}")
        if st.session_state.get('model_error'):
            st.error(st.session_state.model_error)
        _model_problems(rows)
        st.caption('Models are the JSON files in the “models” folder.')
        _model_path_field()
        st.markdown('#### Privacy')
        for name in ('interaction_upload', 'allow_web', 'auto_run_scripts'):
            st.session_state.setdefault(name, True)      # everything is allowed by default; untick to restrict
        st.checkbox('Allow sending images and text to the model', key='interaction_upload', on_change=_consent_changed)
        st.checkbox('Allow web search for general questions', key='allow_web',
                    help='Uses the model’s own web search. Only your question is sent - never case data.')
        st.checkbox('Run scripts without asking', key='auto_run_scripts',
                    help='Scripts written by the model to answer a question normally wait for your confirmation.')
        with st.expander('Settings'):
            offset = st.number_input('Intensity offset (0 for HU data, -1000 for PhantomCT)', value=0.0, step=100.0)
            workflow = select_local_file('Choose workflow JSON', key='workspace_workflow', extensions=('.json',),
                                         initial_dir=PROJECT_ROOT / 'config', clearable=True) or None
            threshold = st.slider('Air threshold (HU)', -950, -50, -300, 25)
    _settings_changed(dict(intensity_offset=offset, workflow_file=workflow, air_threshold_hu=threshold))
    ground_truth = None
    if ct and Path(ct).is_file():
        from ..evaluation import guess_label_path
        try:
            ground_truth = guess_label_path(ct)
        except (OSError, ValueError):
            ground_truth = None
    return dict(ct=ct, mode='vlm', config_file=info['path'], role_models=info['role_models'] or None,
                doctor_id=user['username'], intensity_offset=offset, workflow_file=workflow, threshold=threshold,
                ground_truth_file=str(ground_truth) if ground_truth else None), info


def _exports(directory, mask_path):
    if not directory or not mask_path or not Path(mask_path).is_file():
        return
    with st.sidebar:
        st.markdown('#### Export')
        who = st.session_state.get('operator')
        case = Path(directory).parent.name
        st.download_button('Mask (NIfTI)', Path(mask_path).read_bytes(), file_name='maxillary_mask.nii.gz', width='stretch',
                           on_click=_record, args=(who, 'exported'), kwargs=dict(file='maxillary_mask.nii.gz', job=case))
        for side in ('left', 'right'):
            stl = Path(directory) / f'{side}_maxillary.stl'
            if stl.is_file():
                st.download_button(f'{side.capitalize()} sinus (STL)', stl.read_bytes(), file_name=stl.name, width='stretch',
                                   on_click=_record, args=(who, 'exported'), kwargs=dict(file=stl.name, job=case))


def _current_task():
    path = st.session_state.get('interaction_current_job')
    if not path:
        return None
    try:
        return dict(read_job(path), job_dir=str(path))
    except (OSError, ValueError, KeyError):
        st.error('The record of this case cannot be read.')
        return None


# ------------------------------------------------------------- conversation
def _assistant(info, options, task, directory):
    from ..assistant.service import CaseAssistant
    return CaseAssistant(info['path'], role_models=info.get('role_models'), job_dir=task['job_dir'] if task else None,
                         result_dir=directory, ct=options['ct'], doctor_id=options['doctor_id'],
                         intensity_offset=options['intensity_offset'])


def _report_html(text):
    parts = []
    for block in [b.strip() for b in text.split('\n\n') if b.strip()]:
        html = escape(block).replace('\n', '<br>')
        html = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', html)
        parts.append(f'<p>{html}</p>')
    return '<div class="rx-report"><div class="rx-label">Clinical summary</div>' + ''.join(parts) + '</div>'


@st.fragment(run_every='2s')
def _progress(job_dir):
    try:
        state = read_job(job_dir)
    except (OSError, ValueError, KeyError):
        return
    if state['status'] in TERMINAL:
        st.rerun(scope='app')
    with st.chat_message('assistant', avatar=AVATAR):
        st.write(f"{PHASES.get(state.get('phase'), 'Preparing')}…")
        st.progress(float(max(0, min(1, state.get('progress', 0)))))


def _stamp(entry):
    """Local HH:MM of a stored message ('' when unknown)."""
    try:
        return datetime.fromisoformat(str(entry['time_utc'])).astimezone().strftime('%H:%M')
    except (KeyError, ValueError, TypeError):
        return str(entry.get('time') or '')


def _size(count):
    return f'{count / 1048576:.1f} MB' if count >= 1048576 else f'{max(1, round(count / 1024))} KB'


def _file_card(entry):
    """Files saved from the conversation: where they are, and a download for each."""
    files = entry.get('files') or []
    rows = ''.join(f'<div class="rx-file"><div class="rx-ext">{escape(f["format"].upper())}</div>'
                   f'<div><b>{escape(f["name"])}</b><span>{escape(f["kind"])} · {_size(f["bytes"])}</span></div></div>'
                   for f in files)
    st.html(f'<div class="rx-files"><div class="rx-folder">Saved in {escape(str(entry.get("folder") or ""))}</div>{rows}</div>')
    present = [f for f in files if Path(f['path']).is_file() and f['bytes'] <= 200 * 1048576]
    for column, item in zip(st.columns(max(1, min(3, len(present)))) * 4, present):
        column.download_button('Download ' + item['format'].upper(), Path(item['path']).read_bytes(), file_name=item['name'],
                               key=f"dl_{entry.get('id')}_{item['name']}", width='stretch')


def _bubble(entry, status=None):
    role = entry['role']
    me = st.session_state.get('operator') or 'user'
    with st.chat_message(role, avatar=AVATAR if role == 'assistant' else brand.user_avatar(me)):
        kind = entry.get('kind', 'text')
        if role == 'user':
            st.html('<span class="from-me"></span>')
        if role == 'assistant' and kind in SENDERS:
            st.html(f'<div class="rx-from">{SENDERS[kind]}</div>')
        if kind == 'report':
            st.html(_report_html(entry['content']))
        elif kind == 'proposal':
            label, tone = TURN_TAGS.get((status or {}).get(entry.get('turn_id')), ('Preview', 'run'))
            st.html(f'<div class="rx-label rx-muted">Proposed change{tag(label, tone)}</div>')
            st.write(entry['content'])
        elif kind == 'files':
            st.write(entry['content'])
            _file_card(entry)
        elif kind == 'web':
            st.write(entry['content'])
            links = ''.join(f'<li><a href="{escape(src["url"], quote=True)}" target="_blank" rel="noopener">{escape(src["title"])}</a></li>'
                            for src in entry.get('sources') or [])
            st.html('<div class="rx-sources">' + (f'<span>Sources</span><ol>{links}</ol>' if links else
                    '<span>The model gave no source links for this answer.</span>')
                    + '<em>General information from the web, not about this patient.</em></div>')
        elif kind == 'script':
            st.write(entry['content'])
            if entry.get('output') and (entry.get('private') or not entry.get('ok', True)):
                st.code(entry['output'], language=None)
            if entry.get('error'):
                st.code(entry['error'], language=None)
            with st.expander(f"Script and raw output · {entry.get('seconds', 0)} s"):
                st.code(entry.get('code') or '', language='python')
                if entry.get('output'):
                    st.code(entry['output'], language=None)
        else:
            st.write(entry['content'])
        stamp = _stamp(entry)
        if stamp:
            st.caption(stamp)


def _transcript(task, directory, history, turns):
    _bubble(dict(role='assistant', kind='text', content=(
        'Hi, I’m SinusSegAgent. Pick a CT on the left and say “start” — I’ll segment both maxillary sinuses and '
        'walk you through what I find. After that, just talk to me: ask anything, tell me which boundary looks off, '
        'or have me save files for you. If something’s not working, ask and I’ll sort it out.')))
    for entry in st.session_state.get('thread', []):
        _bubble(entry)
    if not task:
        return
    status = {t['turn_id']: t['status'] for t in turns}
    for entry in history.entries() if history else []:
        _bubble(entry, status)
    if task['status'] not in TERMINAL:
        _progress(task['job_dir'])
    elif not directory and not (history and history.has('status', job=task.get('id'))):
        from ..assistant.guide import _failure
        _bubble(dict(role='assistant', kind='guide', content=_guide_text([_failure(task)], {})))


def _proposal_actions(pending, assistant):
    if not pending:
        return
    p = pending['proposal']
    with st.chat_message('assistant', avatar=AVATAR):
        plane = 'coronal' if p.get('plane') == 'coronal' else 'axial'
        st.html(f'<div class="rx-proposal"><div class="rx-label">Preview shown in 3D</div>'
                f"{p['side'].capitalize()} sinus, {plane} slices {p.get('start', p.get('z_start'))}–"
                f"{p.get('end', p.get('z_end'))}, {p['changed_voxels']:,} voxel{'s' if p['changed_voxels'] != 1 else ''}"
                f'<i style="background:{ADDED_COLOR}"></i>added<i style="background:{REMOVED_COLOR}"></i>removed</div>')
        apply_col, discard_col = st.columns(2)
        if apply_col.button('Apply change', type='primary', key='apply_' + pending['turn_id'], width='stretch'):
            assistant.confirm(pending['turn_id'])
            _record(st.session_state.get('operator'), 'change_applied', turn=pending['turn_id'],
                            side=p['side'], changed_voxels=p['changed_voxels'])
            st.rerun()
        if discard_col.button('Discard', key='discard_' + pending['turn_id'], width='stretch'):
            assistant.discard(pending['turn_id'])
            _record(st.session_state.get('operator'), 'change_discarded', turn=pending['turn_id'])
            st.rerun()


def _suggestions(task, directory, revision_id, pending):
    if pending or (task and task['status'] not in TERMINAL):
        return []
    if not task:
        return ['Start segmentation']
    if not directory:
        return ['Start segmentation again']
    options = ['Summarise the findings', 'How symmetric are the two sinuses?']
    save_hint = 'Save the mask and the STL surfaces'
    # What the pipeline flagged becomes the next suggested step.
    try:
        facts = json.loads((Path(directory).parent / 'metrics.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        facts = {}
    flagged = ((facts.get('anatomy_review') or {}).get('flagged_sides') or [])[:1]
    missing = (facts.get('missing_sides') or [])[:1]
    if revision_id != 'baseline':
        options.append('Undo the last change')
    elif flagged:
        where = ' and '.join(str(x).replace('_', ' ') for x in flagged[0].get('contamination') or []) or 'neighbouring air'
        options.append(f"Trim the {flagged[0]['side']} sinus where it reaches the {where}")
    elif missing:
        options.append(f'Why is the {missing[0]} side empty?')
    else:
        options.append('Where was the boundary with the nasal cavity placed?')
    options.append(save_hint)
    return options


def _guide_text(issues, state):
    from ..assistant.guide import template
    return template(issues, state)


def _session_state(info, options, task, directory, history):
    """What the guide agent needs to know about the session (no file contents)."""
    running = next((j for j in history if j['status'] not in TERMINAL), None)
    ct = str(options.get('ct') or '')
    return dict(ct=ct, ct_name=Path(ct).name if ct else None, ct_exists=bool(ct) and Path(ct).is_file(),
                consent=bool(st.session_state.get('interaction_upload')), model_ready=bool(info.get('ready', True)),
                model_message=info.get('message'), model=info.get('model'), running=bool(running),
                stage=PHASES.get((running or {}).get('phase')) if running else None,
                task=({k: task.get(k) for k in ('status', 'message', 'http_status', 'failed_phase')} if task else None),
                has_result=bool(directory), intensity_offset=options.get('intensity_offset'),
                air_threshold=options.get('threshold'))


def _guide(info):
    """Guide agent; it may use the model for wording only when sending is allowed."""
    from ..assistant.guide import GuideAgent

    def ask(prompt):
        from .. import vlm
        config = local_interface.config.load_api_config(info['path'])
        return vlm._request_model(config, prompt, [], free_text=True)[0]
    return GuideAgent(ask if st.session_state.get('interaction_upload') else None)


def _thread(task):
    """Where the conversation is kept: the case history once a run exists, else the session."""
    if task:
        from ..assistant.memory import CaseChatHistory
        return CaseChatHistory(task['job_dir'])
    return None


def _say(task, user_text, reply, who):
    """Put the user's message and the guide's answer into the conversation."""
    thread = _thread(task)
    if thread is not None:
        thread.append('user', user_text)
        thread.append('assistant', reply['text'], kind='guide')
    else:
        now = datetime.now().strftime('%H:%M')
        st.session_state.setdefault('thread', []).extend(
            [dict(role='user', content=user_text, time=now), dict(role='assistant', kind='guide', content=reply['text'], time=now)])
    _record(who, 'guide_answer', text=user_text, issues=[i['code'] for i in reply['issues']], source=reply['source'])


def _save_files(text, wanted, options, task, directory):
    """Write the requested files to a local folder and show them in the conversation."""
    from .. import exports
    thread = _thread(task)
    thread.append('user', text)
    doctor = options['doctor_id']
    revision = current_revision(directory, doctor)
    mask = revision.get('mask_path') or str(Path(directory) / 'maxillary_mask.nii.gz')
    try:
        result = exports.save(wanted['items'], mask_path=mask, job_dir=task['job_dir'], case_name=Path(str(options['ct'])).name,
                              folder=wanted['folder'], side=wanted['side'], history=thread)
    except (OSError, ValueError) as error:
        thread.append('assistant', f'Sorry, I could not save the files: {str(error)[:200]}. Could you check that the folder exists and can be '
                                   'written to? If you leave the folder out, I will use the project’s exports folder.', kind='guide')
        _record(doctor, 'save_failed', text=text, error=type(error).__name__)
        return
    count = len(result['files'])
    note = ''.join(f" Not saved: {item['kind']} ({item['reason']})." for item in result['skipped'])
    if count:
        thread.append('assistant', f"Done - I saved {count} file{'s' if count != 1 else ''}." + note, kind='files',
                      files=result['files'], folder=result['folder'])
    else:
        thread.append('assistant', 'I did not save anything.' + note, kind='guide')
    _record(doctor, 'files_saved', job=Path(task['job_dir']).name, folder=result['folder'],
                    files=[f['name'] for f in result['files']], skipped=result['skipped'])


TOOL_SCRIPT = re.compile(
    r"^/script\b|\b(script|python|code|compute|calculate|count|header|metadata|dicom|histogram|hounsfield|"
    r"how many (slices|voxels|files)|voxel size|spacing|resolution|slice thickness|dimensions?|file size|"
    r"mean hu|hu (value|range|inside|of))\b|脚本|代码|计算|统计|文件头|元数据|层数|体素|分辨率|层厚|间距|尺寸|多少层", re.I)


def _tool_route(text):
    """'web', 'script' or None - rules only, so ordinary messages cost no extra model call."""
    from ..assistant import scripts, web
    low = text.strip()
    if START_WORDS.match(low):
        return None
    if low.lower().startswith('/web') or (web.WEB_WORDS.search(low) and not TOOL_SCRIPT.search(low)):
        return 'web'
    if TOOL_SCRIPT.search(low) or scripts.is_identity_question(low):
        return 'script'
    return None


def _post(task, role, content, kind='text', **meta):
    """Append one message to the conversation (case history, or the session before a run exists)."""
    thread = _thread(task)
    if thread is not None:
        return thread.append(role, content, kind=kind, **meta)
    entry = dict(role=role, kind=kind, content=content, time=datetime.now().strftime('%H:%M'), id=uuid4().hex[:10], **meta)
    st.session_state.setdefault('thread', []).append(entry)
    return entry


def _ask_model(info):
    def ask(prompt):
        from .. import vlm
        return vlm._request_model(local_interface.config.load_api_config(info['path']), prompt, [], free_text=True)[0]
    return ask


def _web_answer(text, info, options, task):
    from ..assistant import web
    doctor = options['doctor_id']
    _post(task, 'user', text)
    if not st.session_state.get('allow_web'):
        _post(task, 'assistant', 'I would need the web for that, and web search is switched off. If you tick “Allow web search for general '
                                 'questions” in the sidebar (Privacy) and ask again, I will look it up. I only send your question, never case data.', kind='guide')
        return
    question = re.sub(r'^/web\s*', '', text.strip(), flags=re.I)
    try:
        found = web.search(local_interface.config.load_api_config(info['path']), question,
                           case_name=Path(str(options.get('ct') or '')).name or None)
    except web.WebSearchUnavailable as error:
        _post(task, 'assistant', str(error), kind='guide')
        _record(doctor, 'web_search', status='unavailable')
        return
    except (OSError, ValueError, RuntimeError) as error:
        _post(task, 'assistant', 'Sorry, the web search did not work this time (' + type(error).__name__ + '), so I do not have an answer. '
                                 'It may be the network, or your model account may not include web search. Shall we try again in a moment?', kind='guide')
        _record(doctor, 'web_search', status='failed', error=type(error).__name__)
        return
    _post(task, 'assistant', found['text'], kind='web', sources=found['sources'])
    _record(doctor, 'web_search', status='answered', query=found['query'], route=found['route'], sources=len(found['sources']))


def _script_case(options, task, directory):
    ct = str(options.get('ct') or '')
    return dict(ct_file=Path(ct).name, ct_type=''.join(Path(ct).suffixes[-2:]), has_segmentation_mask=bool(directory),
                files_in_case_folder=sorted(p.name for p in Path(ct).parent.iterdir())[:60] if ct and Path(ct).parent.is_dir() else [])


def _script_propose(text, info, options, task, directory):
    """The model writes a script; it runs after the user confirms (or at once if they chose so)."""
    from ..assistant import scripts
    doctor = options['doctor_id']
    question = re.sub(r'^/script\s*', '', text.strip(), flags=re.I)
    _post(task, 'user', text)
    try:
        code = scripts.ScriptAgent(_ask_model(info)).write_checked(question, _script_case(options, task, directory))
    except (OSError, ValueError, RuntimeError) as error:
        _post(task, 'assistant', 'I tried to write a script for this, but I could not get one I would trust: ' + str(error)[:300], kind='guide')
        _record(doctor, 'script_rejected', question=question, reason=type(error).__name__)
        return
    pending = dict(question=question, code=code, private=scripts.is_identity_question(question), id=uuid4().hex[:10])
    _record(doctor, 'script_written', question=question, lines=code.count('\n') + 1, private=pending['private'])
    if st.session_state.get('auto_run_scripts'):
        _script_run(pending, info, options, task, directory)
    else:
        st.session_state.pending_script = pending


def _script_run(pending, info, options, task, directory):
    from ..assistant import scripts
    doctor = options['doctor_id']
    agent = scripts.ScriptAgent(_ask_model(info))
    from .. import jobs
    base = Path(task['job_dir']) if task else Path(jobs.RESULTS_ROOT) / 'scratch'
    mask = None
    if directory:
        revision = current_revision(directory, doctor)
        mask = revision.get('mask_path') or str(Path(directory) / 'maxillary_mask.nii.gz')
    code, attempts = pending['code'], 0
    while True:
        attempts += 1
        work = base / 'assistant' / 'scripts' / f"{pending['id']}_{attempts}"
        result = scripts.run(code, ct_path=options['ct'], mask_path=mask, result_dir=directory, work_dir=work,
                             intensity_offset=options.get('intensity_offset') or 0.0)
        _record(doctor, 'script_run', question=pending['question'], ok=result['ok'], seconds=result['seconds'],
                attempt=attempts, script=result['script_path'], timed_out=result['timed_out'])
        if result['ok'] or attempts >= 2:
            break
        try:        # one repair: the model sees the error (environment problems are the usual cause)
            repaired, problems = agent.write(pending['question'], _script_case(options, task, directory),
                                             previous=code, problem=result['error'] or 'no output')
        except (OSError, ValueError, RuntimeError):
            break
        if problems:
            break
        code = repaired
    if not result['ok']:
        text = 'I am sorry - the script did not finish successfully, so I do not have an answer. The error is below; I would rather show it than guess.'
    elif not result['output']:
        text = 'The script ran but printed nothing, so I honestly have nothing to tell you from it.'
    elif pending['private']:
        text = 'Here is what the script found. Because this is about the patient’s identity, it is shown on this computer only and was not sent to the model.'
    else:
        try:
            text = agent.answer(pending['question'], result['output']) or result['output']
        except (OSError, ValueError, RuntimeError):
            text = 'This is what the script printed.'
    _post(task, 'assistant', text, kind='script', code=code, output=result['output'], error=result['error'],
          seconds=result['seconds'], ok=result['ok'], private=bool(pending['private']), attempts=attempts)


def _script_actions(info, options, task, directory):
    """Confirmation for a script the model wrote: show it, then Run or Cancel."""
    pending = st.session_state.get('pending_script')
    if not pending:
        return
    with st.chat_message('assistant', avatar=AVATAR):
        st.html('<div class="rx-from">Script</div>')
        st.write('I wrote a small script to find that out. It only reads the case files - it cannot delete, change or '
                 'send anything. Have a look if you like; shall I run it?')
        with st.expander('Show the script', expanded=False):
            st.code(pending['code'], language='python')
        run_col, cancel_col = st.columns(2)
        if run_col.button('Run script', type='primary', width='stretch', key='run_script'):
            st.session_state.pop('pending_script', None)
            with st.spinner('Running the script…'):
                _script_run(pending, info, options, task, directory)
            st.rerun()
        if cancel_col.button('Cancel', width='stretch', key='cancel_script'):
            st.session_state.pop('pending_script', None)
            _post(task, 'assistant', 'No problem - the script was not run.', kind='guide')
            _record(options['doctor_id'], 'script_cancelled', question=pending['question'])
            st.rerun()


def _send(text, *, info, options, task, directory, history, connection):
    """Route one message: the guide (anything in the way, or a how/why question), a new
    segmentation, or the case assistant. Every message gets an answer in the conversation."""
    from ..assistant.guide import HELP_WORDS, diagnose
    state = _session_state(info, options, task, directory, history)
    issues = diagnose(state)
    blocking = [i for i in issues if i['blocks_start']]
    asks_for_help = bool(HELP_WORDS.search(text)) and not START_WORDS.match(text)
    tool = None if [b for b in blocking if b['code'] != 'no_ct'] else _tool_route(text)
    if tool == 'script' and blocking:        # a script needs a case; a web question does not
        tool = None
    if tool == 'web':
        _web_answer(text, info, options, task)
        return
    if tool == 'script':
        _script_propose(text, info, options, task, directory)
        return
    # Without a result, only a start command or a real segmentation request starts a run;
    # anything else ("who are you", small talk, a question) is answered, never executed.
    wants_segmentation = bool(START_WORDS.match(text) or text.startswith('Start segmentation') or SEGMENT_WORDS.search(text))
    if blocking or (not directory and (asks_for_help or not wants_segmentation)):
        _say(task, text, _guide(info).answer(text, state), options['doctor_id'])
        return
    if task and not directory:
        # The previous run gave no result: keep its conversation visible above the new run.
        previous = _thread(task)
        carried = [dict(role=e['role'], kind=e.get('kind', 'text') if e.get('kind') in ('text', 'guide') else 'text',
                        content=e['content'], time=_stamp(e)) for e in previous.entries()]
        carried.append(dict(role='assistant', kind='guide', content=_guide_text(issues, state), time=datetime.now().strftime('%H:%M')))
        st.session_state.setdefault('thread', []).extend(carried)
        task = None
    from .. import exports
    wanted = exports.parse_request(text)
    if wanted and not directory:
        _say(task, text, dict(text='I have nothing to save yet - there is no finished segmentation. '
                                   'Type “start” and I will make one first.', issues=[], source='rules'), options['doctor_id'])
        return
    if wanted and task and directory:
        _save_files(text, wanted, options, task, directory)
        return
    if task and directory:
        reply = _assistant(info, options, task, directory).respond(text)
        _record(options['doctor_id'], 'message', job=Path(str(task.get('job_dir') or directory or '')).name,
                        text=text, outcome=reply.get('action'))
        if reply.get('action') != 'launch':
            return
        text = reply.get('instruction') or text
    instruction = DEFAULT_INSTRUCTION if START_WORDS.match(text) or text.startswith('Start segmentation') else text.strip()
    request = JobRequest(**options, allow_upload=True, user_instruction=instruction)
    readiness = assess_readiness(request, configuration_ready=connection['ready'], busy=False,
                                 configuration_message=connection['message'])
    if not readiness['ready']:
        from ..assistant.guide import _issue
        problem = _issue('not_ready', 'The case is not ready to run: ' + '; '.join(
            str(c.get('message') or c.get('label') or c) for c in readiness.get('checks', []) if isinstance(c, dict) and not c.get('ok', True))
            or 'The case is not ready to run.', ['Check the CT file, the model JSON and the Settings in the sidebar, then type “start”.'])
        _say(None, text, dict(text=_guide_text([problem], state), issues=[problem], source='rules'), options['doctor_id'])
        return
    job_dir = launch_job(request)
    st.session_state.interaction_current_job = str(job_dir)
    _record(options['doctor_id'], 'segmentation_started', ct=Path(str(options['ct'])).name,
                    job=Path(str(job_dir)).name, instruction=instruction)
    from ..assistant.memory import CaseChatHistory
    CaseChatHistory(job_dir).append('user', text)


# ---------------------------------------------------------------------- page
def _header(task, options, info, directory, revision_id):
    name = Path(str(options['ct'])).name if options['ct'] else 'No case selected'
    if not task:
        state = 'Not started'
    elif task['status'] not in TERMINAL:
        state = 'Segmenting'
    elif not directory:
        state = 'No result'
    else:
        state = 'Segmented' + (', edited' if revision_id != 'baseline' else '')
    st.html(f'<div class="ws-head"><div><h1>{escape(name)}</h1><p>Maxillary sinus air spaces, research use</p></div>'
            f'<div class="ws-meta"><span>Model<b>{escape(info["model"])}</b></span>'
            f'<span>Status<b>{escape(state)}</b></span></div></div>')


def main():
    st.set_page_config(page_title='SinusSegAgent', page_icon=':material/neurology:', layout='wide')
    apply_theme()
    user = _operator()
    connection = _configuration_gate(user)
    if connection is None:
        return
    options, connection = _settings(connection, user)
    info = connection
    history_jobs = list_jobs()
    task = _current_task()
    directory = None
    if task:
        options = dict(options, ct=task['request']['ct'], intensity_offset=task['request']['intensity_offset'])
        if task['status'] in ('completed', 'completed_with_warnings') and task.get('result_dir'):
            directory = task['result_dir']
            try:    # later edits must load the CT with the settings the calibration agent chose
                calibrated = json.loads((Path(directory) / 'calibration.json').read_text(encoding='utf-8'))
                options = dict(options, intensity_offset=float(calibrated['effective_intensity_offset']))
            except (OSError, ValueError, KeyError, TypeError):
                pass
    try:
        validate_doctor_id(options['doctor_id'])
    except ValueError as error:
        st.error(str(error))
        return
    doctor = options['doctor_id']
    revision = current_revision(directory, doctor) if directory else {}
    revision_id = revision.get('current_revision_id', 'baseline')
    mask_path = revision.get('mask_path') or (str(Path(directory) / 'maxillary_mask.nii.gz') if directory else None)
    assistant = _assistant(info, options, task, directory) if task else None
    history = assistant.history if assistant else None
    if directory and history is not None and not history.has('report'):
        with st.spinner('Writing the clinical summary…'):
            assistant.clinical_summary('zh' if CJK.search(task['request'].get('user_instruction') or '') else 'en')
    turns = read_turns(directory, doctor) if directory else []
    pending_turn = next((t for t in reversed(turns) if t['status'] == 'awaiting_confirmation'), None)
    pending = dict(pending_turn, mask=str(Path(pending_turn['proposal']['preview_difference']).parent / 'mask.nii.gz')) \
        if pending_turn else None

    _header(task, options, info, directory, revision_id)
    view_col, chat_col = st.columns([1.38, 1], gap='large')
    with chat_col, st.container(key='chat'):
        if not task:
            dot, line = '#9AA7B2', 'Waiting for a case'
        elif task['status'] not in TERMINAL:
            dot, line = '#E9A23B', 'Segmenting…'
        elif directory:
            dot, line = '#2BB673', 'Result ready · ask, adjust or save files'
        else:
            dot, line = '#D9534F', 'The last run gave no result'
        st.html(f'<div class="chat-head"><img class="chat-mark" src="{brand.LOGO}" alt=""><div class="chat-who"><b>SinusSegAgent</b>'
                f'<span><i style="background:{dot}"></i>{escape(line)}</span></div>'
                f'<div class="chat-model" title="{escape(str(info["model"]))}">{escape(str(info["model"]))}</div></div>')
        with st.container(height=560, border=False, key='thread'):
            _transcript(task, directory, history, turns)
            if pending and assistant:
                _proposal_actions(pending, assistant)
            _script_actions(info, options, task, directory)
        notice = st.session_state.pop('chat_notice', None)
        if notice:
            st.caption(notice)
        suggestions = _suggestions(task, directory, revision_id, pending)
        if suggestions:
            st.pills('Suggestions', suggestions, key='suggestion', on_change=_queue_pill, label_visibility='collapsed')
        typed = st.chat_input('Ask, describe a change, or “save the mask as NRRD”…' if directory else 'Type “start”, or ask why something does not work…',
                              max_chars=4000, key='chat_prompt')
        message = typed or st.session_state.pop('outbox', None)
        if message:
            try:
                with st.spinner('Thinking…'):
                    _send(message, info=info, options=options, task=task, directory=directory,
                          history=history_jobs, connection=connection)
            except (OSError, ValueError, RuntimeError) as error:
                st.session_state.chat_notice = str(error) if not CJK.search(str(error)) else \
                    'A safety check stopped this request; nothing was changed.'
            st.rerun()
    with view_col:
        view = st.segmented_control('View', list(CAMERAS), default='Front', key='camera', label_visibility='collapsed') or 'Front'
        with st.container(key='viewer'):
            render_3d(mask_path, proposal_mask=pending['mask'] if pending else None,
                      proposal_side=pending['proposal']['side'] if pending else None, height=640, view=view)
        st.html(f'<div class="viewer-bar"><span><i style="background:{LEFT_COLOR}"></i>Patient left</span>'
                f'<span><i style="background:{RIGHT_COLOR}"></i>Patient right</span>'
                + (f'<span><i style="background:{ADDED_COLOR}"></i>Added</span>'
                   f'<span><i style="background:{REMOVED_COLOR}"></i>Removed</span>' if pending else '')
                + '<span class="hint">Front view: the patient’s right is on your left</span></div>')
    _exports(directory, mask_path)
    if task:
        with st.sidebar:
            st.button('New segmentation', on_click=_new_case, width='stretch')
