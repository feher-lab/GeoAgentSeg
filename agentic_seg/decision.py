"""The decision step and its controller.

A decision is a small set of options prepared by a tool, a default taken from a
rule, and (optionally) a model that picks one. The controller is the only code that
turns an answer into a choice:

* the model sees options, never voxels, and can only return option IDs;
* an answer that does not parse or names something that was not offered is discarded
  and the default is used (the case is never lost to a malformed answer);
* task-level checks (``enforce``) can replace or complete a syntactically valid choice;
* every decision leaves a record: options, default, raw answer, final choice, source.

Five modes share this code: ``default`` (no model, no cost), ``vlm``, ``oracle`` (the best
option according to a reference mask - the ceiling of the option set) and two controls for the
question "does the model's choice help?": ``random`` (a random choice, then the same controller
checks a model answer gets - the floor of the option set) and ``vlm_blind`` (the same model and
prompt, but no image is attached: does the model use what it sees, or only the table?).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import random as _random

from . import prompts
from .priors import candidate_features, default_selection, passes

MODES = ('default', 'vlm', 'oracle', 'random', 'vlm_blind')
# How mode oracle assigns candidates; reports made by an older rule are recomputed by evaluate.
ORACLE_RULE = 'joint_greedy'
MODEL_MODES = ('vlm', 'vlm_blind')

BLIND_NOTE = ('NO IMAGES ARE ATTACHED IN THIS RUN. Ignore any reference to images above and decide from the '
              'text and the table alone.')


@dataclass
class Record:
    step: str
    kind: str
    options: list
    default: object
    choice: object = None
    source: str = 'default'
    notes: list = field(default_factory=list)
    model: dict | None = None

    def to_dict(self):
        return dict(self.__dict__)


class Decision:
    """Interface of one decision step; subclasses supply options, default and checks."""

    name = 'decision'
    kind = 'choice'
    supplementary = ()

    def option_ids(self):
        raise NotImplementedError

    def default(self):
        raise NotImplementedError

    def request(self, escalated=False):
        """(prompt, image paths, JSON schema) for the model."""
        raise NotImplementedError

    def parse(self, payload):
        """Validated choice from the model's JSON; raises ValueError when unusable."""
        raise NotImplementedError

    def enforce(self, choice):
        """Controller checks beyond syntax: (final choice, notes)."""
        return choice, []

    def oracle(self):
        """Best choice according to the reference, or None when there is no reference."""
        return None

    def second_look(self, payload, choice):
        """Reason to ask once more with the supplementary images, or None."""
        return None

    def random_choice(self, rng):
        """A uniformly random choice among the options (the floor of the option set)."""
        raise NotImplementedError


class ApiModel:
    """A configured vision model, reached through the project's existing adapter layer.

    ``config`` is a ``sinus_vlm.config.APIConfig`` (any provider or a local server). The
    call is audited by the same journal as the sinus pipeline when one is active.
    """

    def __init__(self, config):
        self.config = config

    def __call__(self, prompt, images, schema):
        from sinus_vlm import vlm
        raw, provenance = vlm._request_model(self.config, prompt, list(images), output_schema=schema)
        return raw, provenance


class BlindModel:
    """The same model and prompt with every image removed (control: is the image used at all?)."""

    def __init__(self, model):
        self.model = model
        self.config = getattr(model, 'config', None)

    def __call__(self, prompt, images, schema):
        return self.model(prompt.rstrip() + '\n\n' + BLIND_NOTE, [], schema)


def _load_json(raw):
    if isinstance(raw, (dict, list)):
        return raw
    text = str(raw).strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    return json.loads(text)


def _provider_refused(error):
    try:
        from sinus_vlm.api_clients import provider_refused
        return bool(provider_refused(error))
    except Exception:
        return False


def decide(decision, mode='default', model=None, rng=None):
    """Run one decision under the controller: (choice, Record)."""
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}.')
    default = decision.default()
    record = Record(decision.name, decision.kind, decision.option_ids(), default, default, 'default')
    if mode == 'random':
        picked = decision.random_choice(rng or _random.Random(0))
        final, notes = decision.enforce(picked)
        record.choice, record.notes = final, [f'random pick {json.dumps(picked)}'] + notes
        record.source = 'random' if final == picked else 'random_completed_by_controller'
        return final, record
    if mode == 'oracle':
        best = decision.oracle()
        if best is None:
            record.notes.append('no reference for this decision: default used')
        else:
            record.choice, record.source = best, 'oracle'
        return record.choice, record
    if mode == 'default' or model is None:
        return record.choice, record
    record.model = dict(answers=[], usage=[])
    try:
        payload, choice = _ask(decision, model, record, escalated=False)
        reason = decision.second_look(payload, choice)
        if reason and decision.supplementary:
            record.notes.append('second look with other views: ' + reason)
            payload, choice = _ask(decision, model, record, escalated=True)
    except (ValueError, TypeError, KeyError) as error:
        # json.JSONDecodeError is a ValueError: an unusable answer never costs the case.
        record.source = 'default_after_unusable_answer'
        record.notes.append('model answer unusable: ' + str(error)[:200])
        return record.choice, record
    except Exception as error:
        if not _provider_refused(error):
            raise          # network / authentication problems must be visible, not hidden by a default
        record.source = 'default_after_provider_refusal'
        record.notes.append('provider refused the request: ' + str(error)[:200])
        return record.choice, record
    final, notes = decision.enforce(choice)
    record.choice = final
    record.source = 'model' if final == choice else 'model_completed_by_controller'
    record.notes += notes
    return final, record


def _ask(decision, model, record, escalated):
    prompt, images, schema = decision.request(escalated)
    raw, provenance = model(prompt, images, schema)
    payload = _load_json(raw)
    record.model['answers'].append(payload)
    if isinstance(provenance, dict):
        record.model['usage'].append(provenance.get('usage'))
        record.model.update({k: provenance.get(k) for k in ('provider', 'model', 'returned_model') if k in provenance})
    return payload, decision.parse(payload)


class SelectionDecision(Decision):
    """Which option is which target. Choice: {target name: [candidate ids]}."""

    kind = 'selection'

    def __init__(self, spec, candidates, frame, images=(), supplementary=(), overlap=None, name='select'):
        self.spec, self.candidates, self.frame = spec, candidates, frame
        self.images, self.supplementary = list(images), list(supplementary)
        self.overlap = overlap            # callable(target name, ids) -> Dice against the reference, or None
        self.name = name
        self.features = {c['id']: candidate_features(c, frame) for c in candidates}
        from .operators import conflicts
        self.clash = conflicts(candidates)   # two-level options: a region excludes its own parts
        self.prior_choice, self.prior_audit = default_selection(spec, candidates, frame)

    def option_ids(self):
        return [c['id'] for c in self.candidates]

    def default(self):
        return {name: list(ids) for name, ids in self.prior_choice.items()}

    def table(self):
        keys = ('x_mm', 'ap', 'si')
        return [dict(id=c['id'], volume_ml=c['volume_ml'], center_ras_mm=c['center_ras_mm'],
                     extent_mm=c.get('extent_mm'), touches_scan_top_or_bottom=c['touches_z_boundary'],
                     **({'part_of': c['part_of']} if c.get('part_of') is not None else {}),
                     **({'whole_of': c['split_into']} if c.get('split_into') else {}),
                     **{k: round(self.features[c['id']][k], 2) for k in keys}) for c in self.candidates]

    def request(self, escalated=False):
        images = self.images + (self.supplementary if escalated else [])
        return prompts.selection_prompt(self.spec, self.table(), escalated), images, prompts.selection_schema(self.spec)

    def parse(self, payload):
        if not isinstance(payload, dict) or not isinstance(payload.get('selections'), list):
            raise ValueError('Expected a JSON object with a "selections" list.')
        available = set(self.option_ids()); names = {t.name: t for t in self.spec.targets}
        choice, used = {}, set()
        for item in payload['selections']:
            if not isinstance(item, dict):
                raise ValueError('Each selection must be an object.')
            name, ids = item.get('target'), item.get('candidate_ids')
            if name not in names or name in choice:
                raise ValueError('Unknown or repeated target name.')
            if not isinstance(ids, list) or not ids or len(ids) > names[name].max_parts:
                raise ValueError(f'Target {name}: candidate_ids must list 1 to {names[name].max_parts} IDs.')
            if any(type(i) is not int or i not in available or i in used for i in ids) or len(set(ids)) != len(ids):
                raise ValueError(f'Target {name}: unknown, non-integer or repeated candidate ID.')
            if any(j in self.clash.get(i, ()) for i in ids for j in list(used) + ids):
                raise ValueError(f'Target {name}: a region and one of its own parts were both selected; choose either the whole region or its parts.')
            confidence = item.get('confidence')
            if confidence is not None and (type(confidence) not in (int, float) or not 0 <= confidence <= 1):
                raise ValueError('Confidence must be null or a number in [0, 1].')
            used.update(ids); choice[name] = list(ids)
        return choice

    def second_look(self, payload, choice):
        if payload.get('need_other_views') is True:
            return 'model asked for other views'
        low = [s.get('target') for s in payload['selections']
               if isinstance(s.get('confidence'), (int, float)) and s['confidence'] < prompts.CONFIDENCE_FLOOR]
        if low:
            return 'low confidence: ' + ', '.join(map(str, low))
        if self.spec.complete_missing and len(choice) < len(self.prior_choice):
            return 'a target with a plausible option was left out'
        return None

    def enforce(self, choice):
        notes, kept = [], {}
        for target in self.spec.targets:
            ids = choice.get(target.name)
            if not ids:
                continue
            if target.prior.veto and not all(passes(self.features[i], target.prior.veto) for i in ids):
                notes.append(f'{target.name}: model chose {ids}, outside the position limits of this target; replaced by the prior')
                continue
            kept[target.name] = list(ids)
            if self.prior_choice.get(target.name) and set(ids) != set(self.prior_choice[target.name]):
                notes.append(f'{target.name}: model chose {ids}, position prior expects {self.prior_choice[target.name]} (model kept)')
        if self.spec.complete_missing:
            completed, _ = default_selection(self.spec, self.candidates, self.frame, fixed=kept)
            for name, ids in completed.items():
                if name not in kept:
                    notes.append(f'{name}: not selected by the model; filled by the position prior with {ids}')
            kept = completed
        return {t.name: kept[t.name] for t in self.spec.targets if t.name in kept}, notes

    def random_choice(self, rng):
        free = self.option_ids()
        rng.shuffle(free)
        choice = {}
        for target in self.spec.targets:
            if free:
                pick = free.pop()
                choice[target.name] = [pick]
                free = [i for i in free if i not in self.clash.get(pick, ())]
        return choice

    def oracle(self):
        """Best assignment of candidates to targets by the reference, made for all targets together.

        Joint greedy: at every step the single (target, candidate) addition with the largest gain
        in that target's Dice is made, over all targets, until no addition helps. A candidate goes
        to one target only. (Taking the targets one after another let an earlier target take a
        candidate that is mostly another target -- e.g. the trachea taking a merged trachea + right
        lung -- so the "ceiling" could fall below the rules.)
        """
        if self.overlap is None:
            return None
        every = [c['id'] for c in self.candidates]
        # Two-level options: greedy can take a whole region and so block its parts for another
        # target; the finest level alone (parts and unsplit regions) is tried as well.
        leaves = [c['id'] for c in self.candidates if not c.get('split_into')]
        middle = [c['id'] for c in self.candidates if not (c.get('split_into') and c.get('part_of') is None)]
        pools = [every] + [pool for pool in (middle, leaves) if len(pool) < len(every)]
        best = None
        for pool in pools:
            choice, total = self._greedy(pool)
            if best is None or total > best[1] + 1e-9:
                best = (choice, total)
        return best[0]

    def _greedy(self, pool):
        targets = {t.name: t for t in self.spec.targets}
        chosen = {name: [] for name in targets}
        score = {name: self.overlap(name, []) or 0.0 for name in targets}
        free = list(pool)
        gains = {}                       # (target, candidate) -> Dice after adding; only the changed target is recomputed

        def refresh(name):
            for cid in free:
                gains[(name, cid)] = self.overlap(name, chosen[name] + [cid]) or 0.0

        for name in targets:
            refresh(name)
        while free:
            best = None
            for (name, cid), value in gains.items():
                if cid not in free or len(chosen[name]) >= targets[name].max_parts:
                    continue
                gain = value - score[name]
                if gain > 1e-9 and (best is None or gain > best[0]):
                    best = (gain, name, cid)
            if best is None:
                break
            _, name, cid = best
            chosen[name].append(cid); free.remove(cid)
            for other in self.clash.get(cid, ()):          # a region and its parts exclude each other
                if other in free:
                    free.remove(other)
            score[name] = gains[(name, cid)]
            for key in [k for k in gains if k[1] not in free or k[0] == name]:
                del gains[key]
            refresh(name)
        return {name: ids for name, ids in chosen.items() if ids}, sum(score.values())


class LevelDecision(Decision):
    """One of a few nested alternatives (optionally 'keep', then 'A', 'B', ...). Choice: one option id."""

    kind = 'level'

    def __init__(self, spec, subject, options, default, question, table, images=(), scores=None, name='level'):
        self.spec, self.subject = spec, subject
        self.options, self._default = list(options), default
        if default not in self.options:
            raise ValueError('The default must be one of the options.')
        self.question, self._table, self.images = question, table, list(images)
        self.scores = scores              # {option: agreement with the reference} or None
        self.name = name

    def option_ids(self):
        return list(self.options)

    def default(self):
        return self._default

    def request(self, escalated=False):
        return (prompts.level_prompt(self.spec, self.subject, self.question, self._table, self._default, self.options),
                self.images, prompts.level_schema(self.options))

    def random_choice(self, rng):
        return rng.choice(self.options)

    def parse(self, payload):
        if not isinstance(payload, dict) or payload.get('choice') not in self.options:
            raise ValueError('choice must be one of ' + ', '.join(self.options))
        return payload['choice']

    def oracle(self):
        if not self.scores or all(v is None for v in self.scores.values()):
            return None
        return max(self.options, key=lambda option: (self.scores.get(option) if self.scores.get(option) is not None else -1.0,
                                                     option == self._default))
