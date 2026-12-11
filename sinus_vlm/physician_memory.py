"""Local, consented, structured physician preferences with case-level voting.

Only human-confirmed choices update preferences. Model outputs, simulations and
rejected drafts never become training evidence. No raw dialogue or images are
stored in the cross-case memory. There is no VLM fine tuning or local VLM.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from uuid import uuid4

from .jobs import write_json
from .local_lock import local_lock


MEMORY_ROOT = Path(__file__).resolve().parents[1] / 'config' / 'doctor_memory'
TARGET = 'maxillary_sinus_aerated_air_space_v1'
CONTEXTS = ('general', 'partial_volume', 'ostium', 'recess')
CHOICES = ('keep', 'tight', 'smooth', 'relaxed', 'edge')
_ID = re.compile(r'[a-zA-Z][a-zA-Z0-9_-]{0,63}\Z')
_HASH = re.compile(r'[a-f0-9]{64}\Z')


def validate_doctor_id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value) or value.lower() in (
            'con', 'prn', 'aux', 'nul', *(f'{p}{i}' for p in ('com', 'lpt') for i in range(1, 10))):
        raise ValueError('医生代号请用字母开头的英文、数字、下划线或短横线，最多 64 字符。')
    return value


@contextmanager
def _locked(directory):
    with local_lock(directory / '.write.lock'):
        yield


def _folder(doctor_id, root=None):
    return (Path(root) if root is not None else MEMORY_ROOT) / validate_doctor_id(doctor_id)


def _events(folder):
    result = []
    for path in sorted((folder / 'events').glob('*.json')):
        value = json.loads(path.read_text(encoding='utf-8'))
        if value.get('target_id') != TARGET or value.get('type') not in ('choice', 'reset', 'retract'):
            raise ValueError('医生记忆格式或目标协议不匹配。')
        result.append(value)
    return result


def fingerprint(doctor_id, *, root=None):
    if not doctor_id:
        return None
    folder = _folder(doctor_id, root)
    digest = sha256()
    for path in sorted((folder / 'events').glob('*.json')):
        digest.update(path.name.encode('utf-8')); digest.update(path.read_bytes())
    return digest.hexdigest()


def record_choice(doctor_id, *, case_sha256, context, choice, confirmation_sha256,
                  event_id=None, source='human', root=None, timestamp=None):
    """Append immutable feedback; caller must bind confirmation to a preview.

    Same event_id is idempotent only if its immutable fields match. Multiple
    revisions of one CT/context replace its vote rather than accumulating votes.
    """
    if context not in CONTEXTS or choice not in CHOICES or source not in ('human', 'simulated_oracle'):
        raise ValueError('无效的反馈情境、选择或来源。')
    if not _HASH.fullmatch(case_sha256) or not _HASH.fullmatch(confirmation_sha256):
        raise ValueError('反馈需要病例与确认预览的 SHA256。')
    folder = _folder(doctor_id, root)
    event_id = event_id or 'feedback_' + uuid4().hex
    if not _ID.fullmatch(event_id):
        raise ValueError('Invalid feedback event ID.')
    identity = dict(type='choice', target_id=TARGET, doctor_id=doctor_id,
                    case_sha256=case_sha256, context=context, choice=choice,
                    confirmation_sha256=confirmation_sha256, source=source, event_id=event_id)
    with _locked(folder):
        events = _events(folder)
        for old in events:
            if old['event_id'] == event_id:
                if any(old.get(k) != v for k, v in identity.items()):
                    raise ValueError('同一反馈 ID 的内容发生变化，已拒绝重复写入。')
                return old
        value = dict(identity, sequence=len(events)+1,
                     timestamp_utc=timestamp or datetime.now(timezone.utc).isoformat())
        write_json(folder / 'events' / f'{value["sequence"]:08d}_{event_id}.json', value)
        return value


def reset_memory(doctor_id, *, root=None):
    """Stop using previous preferences without deleting their audit history."""
    folder = _folder(doctor_id, root)
    with _locked(folder):
        value = dict(type='reset', target_id=TARGET, doctor_id=doctor_id,
                     sequence=len(_events(folder))+1, event_id='reset_'+uuid4().hex,
                     timestamp_utc=datetime.now(timezone.utc).isoformat())
        write_json(folder / 'events' / f'{value["sequence"]:08d}_{value["event_id"]}.json', value)


def retract_choice(doctor_id, event_id, *, root=None):
    folder = _folder(doctor_id, root)
    with _locked(folder):
        events = _events(folder)
        if not any(e['event_id'] == event_id and e['type'] == 'choice' for e in events):
            raise ValueError('找不到需要撤回的医生反馈。')
        previous = next((e for e in events if e['type'] == 'retract' and e.get('retracted_event_id') == event_id), None)
        if previous:
            return previous
        value = dict(type='retract', target_id=TARGET, doctor_id=doctor_id,
            sequence=len(events)+1, event_id='retract_'+uuid4().hex, retracted_event_id=event_id,
            timestamp_utc=datetime.now(timezone.utc).isoformat())
        write_json(folder / 'events' / f'{value["sequence"]:08d}_{value["event_id"]}.json', value)
        return value


def snapshot(doctor_id, *, exclude_case=None, root=None, now=None):
    """Contextual Dirichlet shrinkage, 90-day half-life, >=3 unique cases to adapt.

    Returned probabilities describe *choice preference*, not anatomical accuracy.
    Exact-context retrieval avoids importing ostium preferences into recesses.
    """
    if not doctor_id:
        return dict(enabled=False, target_id=TARGET, contexts={}, style_bias=0.0)
    folder = _folder(doctor_id, root)
    events = _events(folder)
    retracted = {e['retracted_event_id'] for e in events if e['type'] == 'retract'}
    latest = {}
    for event in events:
        if event['type'] == 'reset':
            latest.clear()
        elif event['type'] == 'choice' and event['event_id'] not in retracted and event.get('source') == 'human' and event['case_sha256'] != exclude_case:
            if event['context'] not in CONTEXTS or event['choice'] not in CHOICES:
                raise ValueError('医生记忆含未知选项或情境。')
            latest[(event['case_sha256'], event['context'])] = event
    now = now or datetime.now(timezone.utc)
    contexts = {}
    for context in CONTEXTS:
        relevant = [e for e in latest.values() if e['context'] == context]
        counts = dict.fromkeys(CHOICES, 0.0)
        for event in relevant:
            stamp = datetime.fromisoformat(event['timestamp_utc'])
            if stamp.tzinfo is None:
                raise ValueError('医生反馈时间必须包含时区。')
            age = max(0, (now - stamp).total_seconds() / 86400)
            counts[event['choice']] += math.exp(-math.log(2) * age / 90)
        effective = sum(counts.values())
        posterior = {k: (2 + counts[k]) / (10 + effective) for k in CHOICES}
        adaptive = len(relevant) >= 3 and effective >= 2.5
        # A maximum 0.2 unary shift; it never alters an anatomical hard gate.
        bias = (.2 * (counts['relaxed'] - counts['tight']) / (5 + effective)) if adaptive else 0.0
        contexts[context] = dict(unique_cases=len(relevant), effective_cases=effective,
            preference_probabilities=posterior, adaptive=adaptive, boundary_bias=bias,
            preferred_option=max(posterior, key=posterior.get) if adaptive else None,
            supporting_event_ids=[e['event_id'] for e in relevant[-8:]])
    return dict(enabled=True, doctor_id=doctor_id, target_id=TARGET,
        memory_sha256=fingerprint(doctor_id, root=root), event_count=len(events),
        contexts=contexts, style_bias=contexts['general']['boundary_bias'],
        semantics='Human-confirmed choice preferences; not clinical truth or calibrated accuracy.',
        excluded_current_case=bool(exclude_case))
