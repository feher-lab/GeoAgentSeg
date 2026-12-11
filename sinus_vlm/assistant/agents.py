"""LangChain agents (prompt | model | parser runnables).

Instruction understanding is split across specialised agents so each one has a
narrow job and its output can be checked:

  IntentRouter     what kind of message is this?
  LocationAgent    WHERE: patient side, region words, explicit slices      (text)
  ActionAgent      WHAT: tighten / expand / smooth / fit bone edge, how much (text)
  GroundingAgent   which slices, checked against coronal images            (vision)
  VerifierAgent    does the final command match the request? restate it    (text)

ClinicalReportAgent and QuestionAgent write natural clinical language from the
verified facts only (free text, no JSON).
"""
import json

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda

from ..model_io import extract_json_text
from .llm import chat_model, human_images
from .schemas import ActionSpec, Grounding, Intent, LocationSpec, Verification

LANGUAGE_RULE = 'Write in the language of the physician\'s latest message (English by default).'

from .voice import TEXT_FIELDS, VOICE

INTENT = '''INTENT ROUTER
Classify the physician's latest message in a maxillary-sinus segmentation workstation.
- segment: asks to (re)run the automatic segmentation
- adjust: asks to change the segmentation boundary/shape anywhere
- question: asks about the result, measurements, anatomy, method or reliability
- confirm: accepts the pending preview ("apply", "yes, do it")
- discard: rejects the pending preview ("no", "cancel this change")
- undo: asks to revert the last saved change
- other: greeting or anything else
Return JSON {"intent": ..., "language": "en"|"zh"|"other", "reason": "short"}.'''

LOCATION = '''LOCATION AGENT — where should the segmentation change?
Extract ONLY location information from the physician's request about the maxillary sinus air space.
side: "left"/"right" (patient side by default), "both", or "unspecified".
side_reference: "screen" ONLY if the physician clearly means the picture ("the one on the left of the screen",
"the left one in the 3D view"); "patient" if they say patient left/right or just left/right; else "unspecified".
regions (one or more): whole, anterior, middle, posterior, superior, inferior, medial_wall, lateral_wall, ostium,
alveolar_recess, zygomatic_recess, orbital_floor. Map synonyms: front→anterior, back→posterior, top/roof→superior,
bottom/floor→inferior, near the nose/nasal side→medial_wall, cheek side→lateral_wall, opening→ostium,
tooth roots→alveolar_recess, under the eye→orbital_floor. Use "whole" when no part is named.
slice_numbers: explicit slice numbers only if stated; slice_plane: coronal/axial if stated.
quote: the words that carry the location. If side or region cannot be determined set ambiguous=true and write
ONE short question in "question" (language of the request). Return JSON only.''' + TEXT_FIELDS

ACTION = '''ACTION AGENT — what change does the physician want?
Extract ONLY the requested change to the maxillary sinus air-space segmentation.
operation: tighten (shrink, trim, pull in, remove leak/overflow, too big, includes nasal cavity/ethmoid),
expand (enlarge, include more air, missing part, too small), smooth (jagged, rough, irregular edge),
fit_bone_edge (follow the bony wall, hug the bone, snap to the edge), keep (no change requested).
magnitude: slight / moderate / marked / unspecified. exclude_structures: anatomy that must NOT be included
(nasal_cavity, ethmoid, orbit, …). context: ostium (leak through the opening), recess (recesses),
partial_volume (thin/blurred edges, mucosa contact), else general.
quote: the words carrying the action. If unclear set ambiguous=true and ask ONE short question. JSON only.''' + TEXT_FIELDS

GROUNDING = '''GROUNDING AGENT — choose the exact slices to edit (vision).
You see CORONAL slices of ONE maxillary sinus (patient side stated), posterior→anterior, labelled y=…,
CT on top and the current mask contour below; the vertical axis runs from z(bottom) to z(top) as labelled.
A rule-based candidate range from the physician's words is given. Confirm it or narrow/shift it to where the
requested change is visible (e.g. where the contour leaks medially, where air is missed). Keep the plane of the
candidate unless the words clearly need the other plane. Indices are canonical voxel indices, inclusive.
Never extend beyond the stated sinus extent. If coronal views cannot settle it, set need_other_planes=true.
Return JSON {"plane": "coronal"|"axial", "start": int, "end": int, "confidence": 0..1,
"need_other_planes": false, "rationale": "short visual evidence"}.'''

VERIFY = '''VERIFIER AGENT — independent check before anything is previewed.
Compare the physician's original words with the structured command. Check side (patient side!), location,
direction of change (shrink vs enlarge) and scope. If they agree, set consistent=true and write ONE natural sentence
telling the physician what will be previewed (side, part, change, slice range). If anything conflicts or is
missing, set consistent=false and ask ONE short clarifying question. ''' + TEXT_FIELDS + LANGUAGE_RULE + ' JSON only.'

REPORT = '''CLINICAL REPORTING AGENT
Write a short radiology-style summary of an automatic maxillary sinus segmentation for the treating physician.
Use ONLY the facts provided; never invent findings, measurements or diagnoses. Style: natural clinical prose,
two short paragraphs headed "Findings" and "Impression" (in Chinese use 所见 / 印象), 90–160 words.
Mention: which sinuses were segmented, air volumes (mL) and left/right symmetry, whether the boundary review
found extension into neighbouring spaces, notable boundary corrections, and — only if reference_comparison is
present — the agreement with the reference annotation (Dice) as a research metric. State that the measurement is
the aerated lumen (mucosa/fluid not included). End with one sentence that the result needs physician review.
Do not use bullet points, JSON or code. ''' + LANGUAGE_RULE

QUESTION = '''CLINICAL QUESTION AGENT
Answer the physician's follow-up question about this maxillary sinus segmentation in natural clinical language,
in 1–5 sentences. Use ONLY the case facts and the conversation; if the facts do not contain the answer, say so
plainly and suggest what could be checked. Do not invent measurements or diagnoses. This is a research tool:
do not give treatment advice. If the physician actually asks for a boundary change, tell them you can do it and
ask them to describe the side and part. ''' + LANGUAGE_RULE + VOICE


def _parser(model_cls):
    def parse(message):
        text = extract_json_text(message.content if hasattr(message, 'content') else message)
        return model_cls.model_validate(json.loads(text))
    return RunnableLambda(parse)


def _structured(config, role, system, model_cls):
    prompt = ChatPromptTemplate.from_messages([('system', '{system}'), MessagesPlaceholder('history', optional=True),
                                               ('human', '{text}')])
    llm = chat_model(config, role, schema=model_cls.model_json_schema())
    return prompt.partial(system=system) | llm | _parser(model_cls)


def intent_router(config):
    return _structured(config, 'intent_router', INTENT, Intent)


def location_agent(config):
    return _structured(config, 'location_agent', LOCATION, LocationSpec)


def action_agent(config):
    return _structured(config, 'action_agent', ACTION, ActionSpec)


def verifier_agent(config):
    return _structured(config, 'verifier_agent', VERIFY, Verification)


def grounding_agent(config):
    """Vision agent: the human message carries image paths in additional_kwargs."""
    llm = chat_model(config, 'grounding_agent', schema=Grounding.model_json_schema())

    def build(inputs):
        from langchain_core.messages import SystemMessage
        note = inputs.get('view_note') or ''
        return [SystemMessage(content=GROUNDING + ('\n' + note if note else '')),
                HumanMessage(content=json.dumps(inputs['context'], ensure_ascii=False),
                             additional_kwargs=human_images(inputs['images']))]
    return RunnableLambda(build) | llm | _parser(Grounding)


def report_agent(config):
    prompt = ChatPromptTemplate.from_messages([('system', REPORT), ('human', 'Case facts (JSON):\n{facts}\n\n{request}')])
    return prompt | chat_model(config, 'clinical_report_agent', free_text=True) | RunnableLambda(lambda m: m.content.strip())


def question_agent(config):
    prompt = ChatPromptTemplate.from_messages([('system', QUESTION + '\n\nCase facts (JSON):\n{facts}'),
                                               MessagesPlaceholder('history', optional=True), ('human', '{text}')])
    return prompt | chat_model(config, 'clinical_question_agent', free_text=True) | RunnableLambda(lambda m: m.content.strip())
