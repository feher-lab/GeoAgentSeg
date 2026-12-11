"""The case assistant used by the UI: one call per physician message.

Persists the conversation (CaseChatHistory), runs the LangGraph pipeline inside an
audit journal (every model call logged with keys redacted), and applies the result
through the existing bounded, human-confirmed revision functions.
"""
import json
from pathlib import Path
from uuid import uuid4

from ..audit import RunAudit
from ..config import load_api_config
from .graph import CaseContext, CaseGraph, _language
from .memory import CaseChatHistory


def _fmt(value, digits=1):
    return '—' if value is None else f'{value:.{digits}f}'


def template_summary(facts, language='en'):
    """Deterministic clinical wording; used when the reporting model is unavailable."""
    v = facts.get('volumes_ml') or {}
    present = [s for s in ('right', 'left') if v.get(s)]
    review = facts.get('anatomy_review') or {}
    leaks = [s for s, c in (review.get('contamination') or {}).items() if c]
    ref = ((facts.get('reference_comparison') or {}).get('final') or {})
    removed = {s: x for s, x in (facts.get('peripheral_air_removed_ml') or {}).items() if x}
    if language == 'zh':
        findings = (f"所见：{'双侧' if len(present) == 2 else ('右侧' if present == ['right'] else '左侧')}上颌窦含气腔已分割。"
                    f"含气腔体积右侧 {_fmt(v.get('right'))} mL，左侧 {_fmt(v.get('left'))} mL"
                    + (f"（左/右 {facts['left_right_ratio']}）" if facts.get('left_right_ratio') else '') + '。'
                    + ('边界复核未见延伸至鼻腔或筛窦。' if not leaks else f"复核提示{'、'.join(leaks)}侧边界可能累及邻近结构。")
                    + (f"已去除经窦口外溢的少量含气区（{'、'.join(f'{s} {x} mL' for s, x in removed.items())}）。" if removed else ''))
        if ref.get('left') or ref.get('right'):
            findings += f"与参考标注相比 Dice 右 {_fmt((ref.get('right') or {}).get('dice'), 2)}、左 {_fmt((ref.get('left') or {}).get('dice'), 2)}（研究指标）。"
        return findings + '\n\n印象：上颌窦含气腔自动分割完成，测量仅包括含气部分，不含黏膜或积液；结果需医生复核。'
    sides = 'Both maxillary sinuses were' if len(present) == 2 else f"Only the {present[0] if present else 'no'} maxillary sinus was"
    findings = (f"**Findings.** {sides} segmented. The aerated lumen measures {_fmt(v.get('right'))} mL on the right and "
                f"{_fmt(v.get('left'))} mL on the left"
                + (f" (left/right ratio {facts['left_right_ratio']})" if facts.get('left_right_ratio') else '') + '. '
                + ('The boundary review found no extension into the nasal cavity or ethmoid cells. ' if not leaks
                   else f"The boundary review raised possible extension into neighbouring spaces on the {', '.join(leaks)} side. ")
                + (f"Small peripheral air pockets beyond the ostium were removed ({', '.join(f'{s} {x} mL' for s, x in removed.items())}). " if removed else ''))
    if ref.get('left') or ref.get('right'):
        findings += (f"Against the reference annotation the overlap (Dice) is {_fmt((ref.get('right') or {}).get('dice'), 2)} right "
                     f"and {_fmt((ref.get('left') or {}).get('dice'), 2)} left (research metric). ")
    return findings + ('\n\n**Impression.** Automatic segmentation of the maxillary sinus air spaces is complete. '
                       'Volumes refer to the aerated lumen only (mucosa and fluid excluded); please review before use.')


class CaseAssistant:
    def __init__(self, config_file, *, role_models=None, job_dir=None, result_dir=None, ct=None,
                 doctor_id='dr_a', intensity_offset=0):
        self.config_file, self.role_models = config_file, role_models or {}
        self.job_dir = Path(job_dir) if job_dir else None
        self.result_dir = Path(result_dir) if result_dir else None
        self.ct, self.doctor_id, self.offset = ct, doctor_id, intensity_offset
        self.history = CaseChatHistory(self.job_dir) if self.job_dir else None

    # ------------------------------------------------------------ helpers
    def _configs(self):
        text = load_api_config(self.role_models.get('assistant') or self.config_file)
        vision = load_api_config(self.role_models.get('instruction_grounding') or self.config_file)
        return text, vision

    def _pending(self):
        from ..conversation import read_turns
        if not self.result_dir:
            return None
        return next((t for t in reversed(read_turns(self.result_dir, self.doctor_id))
                     if t['status'] == 'awaiting_confirmation'), None)

    def _revision(self):
        from ..doctor_iterations import current_revision
        return current_revision(self.result_dir, self.doctor_id) if self.result_dir else {}

    def facts(self):
        from .facts import case_facts
        return case_facts(self.job_dir, self.doctor_id) if self.job_dir and self.result_dir else None

    def _journal(self, configs):
        if not self.job_dir:
            raise ValueError('The assistant needs a case (job) directory.')
        folder = self.job_dir / 'assistant' / 'logs' / uuid4().hex[:12]
        return RunAudit(folder, secrets=tuple(c.api_key for c in configs if c.api_key),
                        run_metadata=dict(operation='case_assistant_turn'))

    # ---------------------------------------------------------- public API
    def clinical_summary(self, language='en'):
        """Post the clinical summary once per completed job; returns the entry."""
        if not self.history or not self.result_dir or self.history.has('report'):
            return None
        facts = self.facts()
        text = None
        try:
            configs = self._configs()
            journal = self._journal(configs)
            with journal.activate():
                from .agents import report_agent
                text = report_agent(configs[0]).invoke(dict(facts=json.dumps(facts, ensure_ascii=False, default=str),
                                                            request='Write the summary now.'))
                journal.finish('completed')
        except Exception:
            text = None
        if not text or len(text) < 40:
            text = template_summary(facts, language)
        return self.history.append('assistant', text, kind='report')

    def respond(self, text):
        """Handle one physician message. Returns an action dict for the UI."""
        if self.history:
            self.history.append('user', text)
        configs = self._configs()
        revision = self._revision()
        ctx = CaseContext(text_config=configs[0], vision_config=configs[1], job_dir=self.job_dir,
                          result_dir=self.result_dir, ct=self.ct, doctor_id=self.doctor_id,
                          intensity_offset=self.offset, pending_turn=self._pending(),
                          revision_id=revision.get('current_revision_id', 'baseline'),
                          history=self.history.messages[:-1][-12:] if self.history else [],
                          facts=self.facts())
        work = self.job_dir / 'assistant' / 'work' / uuid4().hex[:12]
        ctx.turn_folder = work
        journal = self._journal(configs)
        with journal.activate():
            try:
                state = CaseGraph(ctx).invoke(text)
                journal.finish('completed')
            except Exception as error:
                journal.finish('failed', error=error)
                return self._say(_language(text), 'I could not process that request (the model reply was not usable). '
                                 'Please try again or rephrase.', '这条请求没能处理（模型回复不可用），请重试或换一种说法。',
                                 kind='error')
        return self._apply(text, state)

    def _say(self, language, en, zh, kind='text', **meta):
        content = zh if language == 'zh' else en
        if self.history:
            self.history.append('assistant', content, kind=kind, **meta)
        return dict(action='message', content=content, kind=kind)

    def _apply(self, text, state):
        from .. import conversation
        from ..doctor_iterations import undo_iteration
        reply, language = state.get('reply') or {}, state.get('language', 'en')
        action = reply.get('action')
        if action == 'launch':
            return dict(action='launch', instruction=text)
        if action == 'message':
            if self.history:
                self.history.append('assistant', reply['content'], kind=reply.get('kind', 'text'))
            return reply
        if action == 'preview':
            folder = conversation.new_turn_folder(self.result_dir, self.doctor_id)
            try:
                turn = conversation.record_structured_turn(self.result_dir, self.ct, self.doctor_id, text,
                    reply['decision'], folder=folder, intensity_offset=self.offset, trace=state.get('trace'),
                    view_policy=reply.get('view_policy'))
            except ValueError as error:
                return self._say(language, f'I could not build that change safely: {error}',
                                 f'无法安全地生成这个修改：{error}', kind='error')
            changed = (turn.get('proposal') or {}).get('changed_voxels', 0)
            if not changed:
                conversation.discard_turn(self.result_dir, self.doctor_id, turn['turn_id'])
                return self._say(language, turn['assistant'] + ' — however, the boundary already satisfies this request: '
                                 'no voxels would change, so nothing was proposed.',
                                 turn['assistant'] + ' 不过该处边界已满足要求，不会改变任何体素，因此没有生成修改。')
            return self._say(language, turn['assistant'], turn['assistant'], kind='proposal', turn_id=turn['turn_id'])
        if action == 'confirm':
            conversation.confirm_turn(self.result_dir, self.ct, self.doctor_id, reply['turn_id'], confirmed=True,
                                      intensity_offset=self.offset)
            v = (self.facts() or {}).get('volumes_ml') or {}
            return self._say(language, f"Applied and saved as a new version. Air volume now {_fmt(v.get('right'))} mL right, "
                             f"{_fmt(v.get('left'))} mL left. Say “undo” to revert.",
                             f"已应用并保存为新版本。当前含气腔体积右 {_fmt(v.get('right'))} mL、左 {_fmt(v.get('left'))} mL。如需撤销请说“撤销”。")
        if action == 'discard':
            conversation.discard_turn(self.result_dir, self.doctor_id, reply['turn_id'])
            return self._say(language, 'Preview discarded; the segmentation is unchanged.', '已放弃该预览，分割未改变。')
        if action == 'undo':
            revision = self._revision()
            undo_iteration(self.result_dir, self.ct, self.doctor_id, expected_revision_id=revision['current_revision_id'],
                           confirmed=True, intensity_offset=self.offset)
            return self._say(language, 'The last saved change was undone.', '已撤销上一次保存的修改。')
        return self._say(language, 'Sorry, I did not understand that.', '抱歉，没有理解这条信息。')

    # UI buttons map to the same deterministic actions
    def confirm(self, turn_id):
        return self._apply('confirm', dict(reply=dict(action='confirm', turn_id=turn_id)))

    def discard(self, turn_id):
        return self._apply('discard', dict(reply=dict(action='discard', turn_id=turn_id)))

    def undo(self):
        return self._apply('undo', dict(reply=dict(action='undo')))
