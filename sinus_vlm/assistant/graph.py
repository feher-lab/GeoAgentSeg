"""LangGraph orchestration of the case assistant.

    route ─┬─ segment ───────────────────────────────────────────────► END (UI launches the job)
           ├─ question ─► answer (QuestionAgent) ────────────────────► END
           ├─ confirm / discard / undo (deterministic) ──────────────► END
           └─ adjust ─► [location ∥ action] ─► resolve ─► ground ─► verify ─► preview ─► END
                                                  └───────── clarify ◄──┘  (any ambiguity)

Every LLM call goes through SinusChatModel (any provider, audited, keys redacted);
every voxel change goes through doctor_iterations' bounded operations and still
needs the physician's explicit confirmation.
"""
from dataclasses import dataclass, field
import json
import operator
import re
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import agents
from .schemas import OPTION_FOR, ActionSpec, LocationSpec
from .tools import (AXIS, REGION_WORDS, candidate_range, geometry, grounding_pages, patient_side, range_has_mask)

CONFIRM = re.compile(r'^\s*(yes|y|ok|okay|sure|apply|confirm|accept|looks good|do it|确认|好|可以|应用|是的)', re.I)
DISCARD = re.compile(r'^\s*(no|nope|cancel|discard|reject|不要|取消|放弃|算了)', re.I)
DIRECTIONS = re.compile(r'\b(but|left|right|anterior|posterior|tight\w*|expand\w*|shrink\w*|enlarg\w*|smooth\w*|more|less)\b|但|左|右|收紧|扩大|平滑|再', re.I)


def _short_reply(pattern, text):
    return len(text) <= 40 and bool(pattern.match(text)) and not DIRECTIONS.search(text)
UNDO = re.compile(r'^\s*(undo|revert|undo (the )?last( change)?|撤销|撤回|恢复上一步)\s*[.!。！]?\s*$', re.I)
START_WORDS = re.compile(r'^\s*(start|go|run|segment|begin|开始|开始分割|分割)\s*[.!。！]?\s*$', re.I)
CJK = re.compile(r'[一-鿿]')


@dataclass
class CaseContext:
    """Everything a turn needs; built by the service, never shown to the model as-is."""
    text_config: Any
    vision_config: Any
    job_dir: Path | None = None
    result_dir: Path | None = None
    ct: str | None = None
    doctor_id: str = 'dr_a'
    intensity_offset: float = 0
    pending_turn: dict | None = None
    revision_id: str = 'baseline'
    history: list = field(default_factory=list)
    facts: dict | None = None
    turn_folder: Path | None = None


class TurnState(TypedDict, total=False):
    text: str
    language: str
    intent: str
    location: dict
    action: dict
    candidate: dict
    command: dict
    reply: dict
    trace: Annotated[list, operator.add]


def _language(text):
    return 'zh' if CJK.search(text or '') else 'en'


def _say(state, en, zh):
    return zh if state.get('language') == 'zh' else en


class CaseGraph:
    def __init__(self, ctx: CaseContext):
        self.ctx = ctx
        self.app = self._build()

    # ------------------------------------------------------------------ routing
    def route(self, state):
        text, ctx = state['text'], self.ctx
        language = _language(text)
        has_mask = ctx.result_dir is not None
        if ctx.pending_turn and _short_reply(CONFIRM, text):
            intent = 'confirm'
        elif ctx.pending_turn and _short_reply(DISCARD, text):
            intent = 'discard'
        elif UNDO.match(text):
            intent = 'undo'
        elif START_WORDS.match(text):
            intent = 'segment'
        else:
            try:
                decision = agents.intent_router(ctx.text_config).invoke(dict(
                    text=text, history=ctx.history[-6:]))
                intent, language = decision.intent, decision.language if decision.language != 'other' else language
            except Exception:
                intent = 'adjust' if has_mask else 'segment'
        if not has_mask and intent in ('adjust', 'confirm', 'discard', 'undo'):
            intent = 'segment'
        return dict(intent=intent, language=language, trace=[dict(agent='intent_router', intent=intent)])

    def after_route(self, state):
        return {'segment': 'segment', 'question': 'answer', 'other': 'answer', 'confirm': 'confirm',
                'discard': 'discard', 'undo': 'undo', 'adjust': 'understand'}[state['intent']]

    # ------------------------------------------------------------ simple nodes
    def segment(self, state):
        return dict(reply=dict(action='launch', instruction=state['text']))

    def answer(self, state):
        ctx = self.ctx
        facts = json.dumps(ctx.facts or {'status': 'no segmentation yet'}, ensure_ascii=False, default=str)
        text = agents.question_agent(ctx.text_config).invoke(dict(text=state['text'], facts=facts,
                                                                  history=ctx.history[-10:]))
        return dict(reply=dict(action='message', kind='text', content=text),
                    trace=[dict(agent='clinical_question_agent')])

    def confirm(self, state):
        return dict(reply=dict(action='confirm', turn_id=self.ctx.pending_turn['turn_id']))

    def discard(self, state):
        return dict(reply=dict(action='discard', turn_id=self.ctx.pending_turn['turn_id']))

    def undo(self, state):
        if self.ctx.revision_id == 'baseline':
            return dict(reply=dict(action='message', kind='text', content=_say(state,
                'There is no saved change to undo — the segmentation is still the original result.',
                '目前没有已保存的修改可撤销，分割仍是最初的结果。')))
        return dict(reply=dict(action='undo'))

    # -------------------------------------------------- instruction pipeline
    def understand(self, state):
        return {}

    def locate(self, state):
        spec = agents.location_agent(self.ctx.text_config).invoke(dict(text=state['text'], history=self.ctx.history[-6:]))
        return dict(location=spec.model_dump(), trace=[dict(agent='location_agent', output=spec.model_dump())])

    def act(self, state):
        spec = agents.action_agent(self.ctx.text_config).invoke(dict(text=state['text'], history=self.ctx.history[-6:]))
        return dict(action=spec.model_dump(), trace=[dict(agent='action_agent', output=spec.model_dump())])

    def resolve(self, state):
        """Deterministic: patient side, region→slice range, ambiguity gate."""
        from .. import doctor_iterations as iterations
        location, action = LocationSpec(**state['location']), ActionSpec(**state['action'])
        side = patient_side(location.side, location.side_reference)
        questions = [q for q in (location.question if location.ambiguous else '', action.question if action.ambiguous else '') if q]
        if side == 'both':
            questions.append(_say(state, 'Which side should I change first — the patient\'s left or right maxillary sinus?',
                                  '先改哪一侧——患者左侧还是右侧上颌窦？'))
        elif side not in ('left', 'right'):
            questions.append(_say(state, 'Which maxillary sinus do you mean — the patient\'s left or right?',
                                  '请问是患者左侧还是右侧的上颌窦？'))
        if action.operation == 'keep' and not questions:
            questions.append(_say(state, 'What should change there — tighten, enlarge, smooth, or follow the bony wall?',
                                  '那里需要怎么改——收紧、扩大、平滑，还是贴合骨壁？'))
        if questions:
            return dict(reply=dict(action='message', kind='clarify', content=' '.join(dict.fromkeys(questions))))
        _, _, current, _, _, _ = iterations._load(self.ctx.result_dir, self.ctx.ct, self.ctx.doctor_id,
                                                   self.ctx.intensity_offset)
        geo = geometry(current)
        if side not in geo:
            return dict(reply=dict(action='message', kind='clarify', content=_say(state,
                f'The {side} maxillary sinus is not part of the current segmentation, so there is nothing to adjust there.',
                f'当前分割里没有患者{"左" if side == "left" else "右"}侧上颌窦，无法在那里调整。')))
        candidate = candidate_range(location, side, geo, current.shape)
        candidate.update(side=side, geometry=geo[side])
        self._mask = current
        return dict(candidate=candidate, trace=[dict(agent='region_resolver', output=candidate)])

    def after_resolve(self, state):
        return 'end' if state.get('reply') else 'ground'

    def ground(self, state):
        """Vision agent; coronal first, other planes only when it asks."""
        from ..view_policy import ESCALATED_NOTE, policy_record
        ctx, candidate = self.ctx, state['candidate']
        volume = self._volume()
        mask, side = self._mask, candidate['side']
        folder = ctx.turn_folder or (ctx.result_dir / '_assistant_tmp')
        images, ys = grounding_pages(volume, mask, side, candidate, folder)
        context = dict(physician_request=state['text'], patient_side=side,
                       location=state['location'], action=state['action'],
                       candidate=dict(plane=candidate['plane'], start=candidate['start'], end=candidate['end'],
                                      description=candidate['description']),
                       sinus_extent=candidate['geometry'], coronal_slices_shown=ys)
        agent = agents.grounding_agent(ctx.vision_config)
        trace = []
        try:
            grounded = agent.invoke(dict(context=context, images=images))
            view = policy_record(False, None, [p.name for p in images])
            if grounded.need_other_planes:
                from ..conversation import _evidence
                extra, _ = _evidence(volume, mask, folder, None, planes='supplementary')
                grounded = agent.invoke(dict(context=context, images=images + extra, view_note=ESCALATED_NOTE))
                view = policy_record(True, 'model_requested_other_planes', [p.name for p in images], [p.name for p in extra])
            command = grounded.model_dump()
            trace.append(dict(agent='grounding_agent', output=command, view_policy=view))
        except Exception as error:
            command = dict(plane=candidate['plane'], start=candidate['start'], end=candidate['end'], confidence=.4,
                           rationale='grounding unavailable; region rule used')
            view = None
            trace.append(dict(agent='grounding_agent', error=f'{type(error).__name__}: {error}'[:200]))
        low, high = candidate['geometry'][command['plane']]
        start, end = max(command['start'], low), min(command['end'], high)
        if start > end or not range_has_mask(mask, side, command['plane'], start, end):
            command.update(plane=candidate['plane'], start=candidate['start'], end=candidate['end'],
                           rationale=(command.get('rationale') or '') + ' [range outside the sinus; region rule kept]')
        else:
            command.update(start=int(start), end=int(end))
        action = ActionSpec(**state['action'])
        command.update(side=side, option=OPTION_FOR[action.operation], context=action.context, view_policy=view)
        return dict(command=command, trace=trace)

    def verify(self, state):
        command, candidate = state['command'], state['candidate']
        summary = dict(patient_side=command['side'], operation=state['action']['operation'], option=command['option'],
                       plane=command['plane'], slices=[command['start'], command['end']],
                       location_words=state['location'].get('regions'),
                       description=f"{command['plane']} slices {command['start']}–{command['end']} of the {command['side']} "
                                   f"sinus (extent {candidate['geometry'][command['plane']]})")
        try:
            check = agents.verifier_agent(self.ctx.text_config).invoke(dict(
                text=f'Physician request: {state["text"]}\nStructured command: {json.dumps(summary, ensure_ascii=False)}'))
        except Exception as error:
            return dict(trace=[dict(agent='verifier_agent', error=str(error)[:200])],
                        command=dict(command, message=self._restate(state)))
        if not check.consistent:
            return dict(reply=dict(action='message', kind='clarify',
                                   content=check.question or check.message or self._restate(state)),
                        trace=[dict(agent='verifier_agent', output=check.model_dump())])
        return dict(command=dict(command, message=check.message or self._restate(state)),
                    trace=[dict(agent='verifier_agent', output=check.model_dump())])

    def after_verify(self, state):
        return 'end' if state.get('reply') else 'preview'

    def preview(self, state):
        c = state['command']
        decision = dict(status='propose', message=c['message'], side=c['side'], option=c['option'], plane=c['plane'],
                        start=c['start'], end=c['end'], context=c['context'])
        return dict(reply=dict(action='preview', decision=decision, view_policy=c.get('view_policy')))

    # ---------------------------------------------------------------- helpers
    def _restate(self, state):
        c, words = state['command'], [REGION_WORDS.get(r, r) for r in state['location'].get('regions', [])]
        verb = {'tight': 'tighten', 'relaxed': 'expand', 'smooth': 'smooth', 'edge': 'fit to the bony wall', 'keep': 'keep'}[c['option']]
        return _say(state, f"I will {verb} {', '.join(words)} of the patient's {c['side']} maxillary sinus "
                           f"({c['plane']} slices {c['start']}–{c['end']}). Please review the preview.",
                    f"将对患者{'左' if c['side'] == 'left' else '右'}侧上颌窦{'、'.join(words)}进行"
                    f"{ {'tight': '收紧', 'relaxed': '扩大', 'smooth': '平滑', 'edge': '贴合骨壁', 'keep': '保持'}[c['option']] }"
                    f"（{'冠状' if c['plane'] == 'coronal' else '轴位'}第 {c['start']}–{c['end']} 层），请检查预览。")

    def _volume(self):
        if not hasattr(self, '_vol'):
            from ..core import load_volume
            self._vol = load_volume(self.ctx.ct, self.ctx.intensity_offset)
        return self._vol

    def _build(self):
        graph = StateGraph(TurnState)
        for name in ('route', 'segment', 'answer', 'confirm', 'discard', 'undo', 'understand', 'resolve',
                     'ground', 'verify', 'preview'):
            graph.add_node(name, getattr(self, name))
        graph.add_node('locate', self.locate)
        graph.add_node('act', self.act)
        graph.add_edge(START, 'route')
        graph.add_conditional_edges('route', self.after_route)
        for name in ('segment', 'answer', 'confirm', 'discard', 'undo', 'preview'):
            graph.add_edge(name, END)
        graph.add_edge('understand', 'locate')
        graph.add_edge('understand', 'act')            # location and action agents run in parallel
        graph.add_edge(['locate', 'act'], 'resolve')
        graph.add_conditional_edges('resolve', self.after_resolve, {'end': END, 'ground': 'ground'})
        graph.add_edge('ground', 'verify')
        graph.add_conditional_edges('verify', self.after_verify, {'end': END, 'preview': 'preview'})
        return graph.compile()

    def invoke(self, text):
        return self.app.invoke(dict(text=text, trace=[]))
