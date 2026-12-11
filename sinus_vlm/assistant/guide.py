"""Guide agent: keeps the conversation coherent when something is in the way.

The clinical agents talk about a finished result. The guide talks about the SESSION:
why a segmentation cannot start or did not finish, what the user has to do next, and
how the workstation is used. It answers in the conversation, never in a side notice.

Two layers:
- ``diagnose(state)`` - deterministic rules turn the session state (CT, consent,
  model, running/failed job and its error) into issues: what is wrong, why, and the
  steps that fix it. This always works, also without a model or consent.
- ``GuideAgent.answer`` - when the user allowed sending and a model is connected, the
  model phrases the answer to the user's actual question from those issues and a short
  description of the workstation (text only; no image, no patient data). Otherwise the
  deterministic text is used. The model cannot invent causes: it only receives facts.
"""
import json
import re

from .voice import VOICE

HELP_WORDS = re.compile(
    r"\b(why|how|what|where|when|help|can'?t|cannot|won'?t|doesn'?t|didn'?t|not (start|work)|error|fail(ed|s)?|stuck|"
    r"problem|wrong)\b|[?？]\s*$|为什么|为何|怎么|怎样|如何|无法|不能|没有|没法|失败|出错|报错|帮助|卡住|哪里",
    re.IGNORECASE)

IDENTITY_WORDS = re.compile(r"who are (you|u)|what are you|your name|what can you do|introduce yourself|你是谁|你叫什么|你能做什么|介绍一下", re.I)
ABOUT = ('I am SinusSegAgent - think of me as a colleague for maxillary sinus CT. I can segment the left and right sinus '
         'air spaces, walk you through the result, adjust a boundary when you describe it, save files in the format you '
         'want, write a small script to look something up in the case files, and search the web when you allow it. '
         'I am a research tool, so I can be wrong: please check my results, and I will tell you when I am not sure.')
WORKSTATION = (
    'About the assistant: ' + ABOUT + ' '
    'How the workstation works: (1) choose a CT in the sidebar - the list shows every CT in the project folder, '
    '"Choose CT" browses anywhere, or paste a path; (2) tick "Allow sending images and text to the model"; '
    '(3) type "start" or describe what to segment; a calibration agent sets intensity offset and air threshold '
    'automatically, the result appears in 3D with a clinical summary; (4) ask questions or describe a boundary change '
    'in plain words - a change is previewed and saved only after "Apply change"; "Discard" or "undo" revert it; '
    '(5) Export in the sidebar gives the mask and STL files. Models are the JSON files in the "models" folder. '
    'Settings (sidebar) hold intensity offset and air threshold if the automatic values must be overridden. '
    'Every operation is written to the "operation_records" folder.')

GUIDE_PROMPT = '''GUIDE AGENT of a maxillary sinus CT segmentation workstation.
You are SinusSegAgent. Answer the user's message: small talk, what you are and can do, how to use the
workstation, or why something did not work. Never start any action yourself.
Use ONLY the facts below (session state, diagnosed issues with their fixes, how the workstation
works). Do not invent causes, settings or features. If there are issues, say plainly what is
wrong and why, then the steps to fix it, most important first. If nothing is wrong, say what the
user can do next. Be brief and concrete (at most 6 short sentences or a short numbered list).
Reply in the language of the user's message. No medical conclusions.''' + VOICE + '''
Facts (JSON):
'''


def _issue(code, problem, steps, blocks=True):
    return dict(code=code, problem=problem, steps=list(steps), blocks_start=blocks)


def _failure(task):
    """Issue for a job that ended without a result."""
    text = str(task.get('message') or '')
    low = text.lower()
    code = task.get('http_status')
    stage = task.get('failed_phase')
    where = f' (stage: {stage})' if stage and stage != 'failed' else ''
    again = 'Then type “start” to run it again.'
    if 'no air candidates' in low:
        tried = re.search(r'tried (.+?)\. Measured values: (.+?)\. Check', text)
        detail = (f' The calibration agent tried {tried.group(1)}; measured values: {tried.group(2)}.' if tried else '')
        return _issue('no_air', 'I could not find any air cavities in this CT, so I had nothing to segment.' + detail,
                      ['Check that the file is a head CT that includes the maxillary sinuses (not a label, a crop of another region or an MRI).',
                       'If the scale is unusual, open Settings in the sidebar and set the intensity offset (for example -1000 when air is stored near 0) and the air threshold.',
                       again])
    if code == 401 or 'unauthorized' in low or 'invalid api key' in low:
        return _issue('key_rejected', 'The model service rejected the API key.',
                      ['Check the key file named in your model JSON (one line, the key only, no quotes).', again])
    if code == 403:
        return _issue('model_forbidden', 'This account is not allowed to use the selected model.',
                      ['Use a model your account can access: change "model" in the JSON in the models folder.', again])
    if code == 404 or 'model_not_found' in low:
        return _issue('model_not_found', 'The model name or the service address was not found.',
                      ['Check "model" (the exact model ID) and "base_url" in the JSON in the models folder.', again])
    if code == 429 or 'rate limit' in low or 'quota' in low:
        return _issue('quota', 'The model service reports a quota or rate limit.',
                      ['Check the billing/quota of the account, or wait a minute.', again])
    if code and 500 <= int(code) < 600:
        return _issue('service_error', f'The model service had an internal error (HTTP {code}).',
                      ['This is on the provider side; wait a moment.', again])
    if any(word in low for word in ('timed out', 'timeout', 'connection', 'urlopen', 'unreachable', 'refused')):
        return _issue('unreachable', 'The model service could not be reached' + where + '.',
                      ['Check the network connection.', 'For a local model (Ollama, vLLM, LM Studio) make sure its server is running.',
                       'Check "base_url" in the model JSON.', again])
    if 'units must explicitly be mm' in low:
        return _issue('no_units', 'The CT file does not state that its voxel sizes are in millimetres.',
                      ['Re-export the CT as NIfTI or NRRD with spatial units set to mm (for example from 3D Slicer).', again])
    if 'expected a 3d ct' in low or 'nan or inf' in low or 'invalid spatial affine' in low:
        return _issue('bad_file', 'The file is not a usable 3D CT volume (wrong dimensions, invalid geometry or invalid values).',
                      ['Choose the original CT volume, or re-export it as a 3D NIfTI/NRRD.', again])
    if '已改变' in text or 'changed after' in low:
        return _issue('config_changed', 'The model file or its key changed after the run was submitted.', [again])
    if task.get('status') == 'abstained':
        return _issue('abstained', 'I could not confirm any cavity as a maxillary sinus, so I did not produce a mask - I would rather give you nothing than a wrong structure.',
                      ['Check that the CT includes the maxillary sinuses and is not heavily opacified on both sides.', again])
    readable = text if text and not re.search(r'[一-鿿]', text) else ''
    return _issue('failed', 'I am sorry - the segmentation stopped before I could produce a result' + where + '.'
                  + (f' Reported error: {readable[:300]}' if readable else ''),
                  ['Type “start” and I will try again.',
                   'If it fails again, I honestly do not know the cause yet - the operation_records folder has the full record of this run.'])


def diagnose(state):
    """Ordered issues for the current session state (empty list: nothing is in the way)."""
    issues = []
    task = state.get('task')
    if state.get('running'):
        stage = state.get('stage')
        issues.append(_issue('running', 'I am still working on the segmentation' + (f' (now: {stage})' if stage else '') + '.',
                             ['Give me a moment - the result and a summary will appear here when I am done.']))
        return issues
    if not state.get('model_ready', True):
        issues.append(_issue('no_model', 'No usable model is connected. ' + str(state.get('model_message') or ''),
                             ['Put a model JSON in the models folder (templates are in models/templates) and fill in the model ID and key file.']))
    if not state.get('ct'):
        issues.append(_issue('no_ct', 'No CT is selected yet, so I have nothing to work on.',
                             ['Choose a CT in the sidebar: pick one from the list, press “Choose CT” to browse, or paste its path.']))
    elif not state.get('ct_exists', True):
        issues.append(_issue('ct_missing', 'The selected CT file is no longer at its path.',
                             ['Choose the CT again in the sidebar.']))
    if not state.get('consent'):
        issues.append(_issue('no_consent', 'Sending images and text to the model is not allowed yet, and I need the model to do the segmentation.',
                             ['Tick “Allow sending images and text to the model” in the sidebar (Privacy).']))
    if task and not state.get('has_result') and task.get('status') in ('failed', 'abstained'):
        issue = _failure(task)
        issue['blocks_start'] = False          # the user can simply try again once the cause is fixed
        issues.append(issue)
    return issues


def template(issues, state=None):
    """Deterministic answer in the assistant's own voice: what is wrong, why, and what to do."""
    state = state or {}
    if not issues:
        if state.get('has_result'):
            return ('Nothing is in the way. Ask me anything about the result, or tell me which boundary you would like '
                    'changed - I will show you a preview first and only save it after “Apply change”.')
        return ('We are ready to go. Type “start” and I will segment both maxillary sinuses, or tell me what exactly you '
                'want segmented.')
    if len(issues) == 1:
        issue = issues[0]
        steps = issue['steps']
        lead = 'Here is what happened: ' if issue['code'] not in ('running', 'no_ct', 'no_consent', 'no_model', 'ct_missing') else ''
        body = steps[0] if len(steps) == 1 else 'What I would try:\n' + '\n'.join(f'{i}. {s}' for i, s in enumerate(steps, 1))
        return f"{lead}{issue['problem']}\n\n{body}"
    lines = ['I cannot start just yet - a couple of things are missing:']
    for index, issue in enumerate(issues, 1):
        lines.append(f"{index}. {issue['problem']} {issue['steps'][0]}")
    lines.append('Once that is done, type “start”.')
    return '\n'.join(lines)


class GuideAgent:
    role = 'guide'

    def __init__(self, ask=None):
        """``ask(prompt) -> text`` sends one text-only request to the model; None = no model."""
        self.ask = ask

    def answer(self, text, state):
        """Returns dict(text, issues, source) for one user message."""
        issues = diagnose(state)
        fallback = template(issues, state)
        if IDENTITY_WORDS.search(text):
            fallback = ABOUT + ('' if issues else ' ' + fallback)
            if not issues:      # a fixed fact: no model call needed
                return dict(text=fallback, issues=issues, source='rules')
        if self.ask is None or not state.get('consent') or not state.get('model_ready', True):
            return dict(text=fallback, issues=issues, source='rules')
        facts = dict(user_message=text, issues=[dict(problem=i['problem'], steps=i['steps']) for i in issues],
                     state={k: state.get(k) for k in ('ct_name', 'consent', 'model', 'running', 'stage', 'has_result',
                                                      'intensity_offset', 'air_threshold')},
                     workstation=WORKSTATION)
        try:
            reply = str(self.ask(GUIDE_PROMPT + json.dumps(facts, ensure_ascii=False))).strip()
        except Exception:
            reply = ''
        return dict(text=reply or fallback, issues=issues, source='model' if reply else 'rules')
