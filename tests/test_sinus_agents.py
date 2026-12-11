import json
from types import SimpleNamespace
import numpy as np
import pytest
from sinus_vlm.domain import CaseSelection
from sinus_vlm import sinus_agents as agents


CANDIDATES=[{'id':1},{'id':2},{'id':3}]
PROPOSALS=[dict(side='left',candidate_id=1,confidence=.99,reason='identifier-only-rationale'),
           dict(side='right',candidate_id=2,confidence=.99,reason='identifier-right')]


def verdict(side='left',ident=1,**overrides):
    value=dict(side=side,candidate_id=ident,structure='maxillary_air',decision='accept',purity='isolated',
        contamination=[],evidence=dict(axial='below orbit',coronal='lateral to nasal cavity',sagittal='within visible sinus walls'),
        reason='supported in supplied views')
    value.update(overrides)
    return value


def payload(*rows): return dict(verdicts=list(rows),limitations='Sampled views only.')


def test_agreement_accepts_original_two_sides():
    accepted,decisions,_=agents.adjudicate(PROPOSALS,payload(verdict(),verdict('right',2)),CANDIDATES)
    assert accepted==PROPOSALS and all(d['accepted'] for d in decisions)


def test_reviewer_preserves_all_four_response_ids_and_usage(tmp_path,monkeypatch):
    case,mask=make_case(tmp_path)
    selection=CaseSelection(PROPOSALS,dict(response_id='identifier',
        response_ids=['identifier','boundary','coordinator'],usage={'total_tokens':30},
        refinement_workflow={'api_calls':2}))
    monkeypatch.setattr(agents.MaxillaryMaskReviewerAgent,'run',lambda *a:
        (payload(verdict(),verdict('right',2)),dict(response_id='review',usage={'total_tokens':10}),[]))
    approved,_,audit=agents.review_maxillary_mask(case,selection,mask,object())
    assert approved.provenance['response_ids']==['identifier','boundary','coordinator','review']
    assert approved.provenance['usage']['total_tokens']==40
    assert audit['api_calls']==4


@pytest.mark.parametrize('changes',[dict(purity='merged'),dict(purity='uncertain'),dict(structure='non_maxillary'),
    dict(decision='uncertain'),dict(contamination=['nasal_cavity']),dict(contamination=['ethmoid']),
    dict(evidence=dict(axial='visible',coronal='',sagittal='visible'))])
def test_reviewer_uncertainty_or_other_structure_rejects_even_high_confidence(changes):
    accepted,_,_=agents.adjudicate(PROPOSALS,payload(verdict(**changes),verdict('right',2)),CANDIDATES)
    assert [s['side'] for s in accepted]==['right']


def test_side_or_id_disagreement_is_not_overridden():
    accepted,_,_=agents.adjudicate(PROPOSALS,payload(verdict('left',2),verdict('right',1)),CANDIDATES)
    assert not accepted
    accepted,_,_=agents.adjudicate(PROPOSALS,payload(verdict(ident=3)),CANDIDATES)
    assert not accepted


@pytest.mark.parametrize('rows',[[verdict(ident=999)],[verdict(ident=True)],[verdict(),verdict()],
    [dict(side='left',candidate_id=1)],[verdict(contamination=['unrecognized_anatomy'])]])
def test_invalid_review_cannot_silently_accept(rows):
    with pytest.raises(ValueError): agents.adjudicate(PROPOSALS,payload(*rows),CANDIDATES)


def make_case(tmp_path):
    output=tmp_path/'result';output.mkdir()
    image=output/'candidate.png';image.write_bytes(b'test-image')
    case=SimpleNamespace(options=SimpleNamespace(output=output),candidates=CANDIDATES,image_paths=[image],
        volume=SimpleNamespace(data=np.zeros((12,12,12),np.float32),spacing=np.ones(3)))
    mask=np.zeros((12,12,12),np.uint8);mask[2:5,3:7,2:8]=1;mask[7:10,3:7,2:8]=2
    return case,mask


def test_review_has_no_identifier_rationale_and_can_only_remove_mask(tmp_path,monkeypatch):
    from sinus_vlm import vlm
    case,mask=make_case(tmp_path);before=mask.copy();captured={}
    def request(config,prompt,images,**kwargs):
        captured.update(prompt=prompt,images=images,schema=kwargs['output_schema'])
        return json.dumps(payload(verdict(),verdict('right',2,purity='merged',contamination=['nasal_cavity']))),\
            dict(response_id='review',usage={'prompt_tokens':6,'completion_tokens':2})
    monkeypatch.setattr(vlm,'_request_model',request)
    selection=CaseSelection(PROPOSALS,dict(response_id='identifier',usage={'prompt_tokens':4,'completion_tokens':1}))
    selected,filtered,audit=agents.review_maxillary_mask(case,selection,mask,object())
    assert 'identifier-only-rationale' not in captured['prompt']
    assert 'identifier-right' not in (case.options.output/'agent_review/request.json').read_text(encoding='utf-8')
    assert captured['schema'] is agents.REVIEW_SCHEMA
    assert np.array_equal(mask,before)
    # A contaminated side is KEPT and flagged for the physician, never deleted.
    assert np.array_equal(filtered,mask)
    assert audit['accepted_sides']==['left','right'] and audit['rejected_sides']==[]
    assert audit['confirmed_sides']==['left']
    assert audit['flagged_sides'][0]['side']=='right' and audit['flagged_sides'][0]['contamination']==['nasal_cavity']
    assert selected.selections[1]['review_flag']=='reviewer_did_not_confirm'
    assert selected.provenance['usage']['prompt_tokens']==10
    assert selected.provenance['response_ids']==['identifier','review']
    assert [p.name for p in captured['images']]==['mask_coronal_01.png','candidate.png']
    assert audit['view_policy']['reviewer']=='coronal_only'
    assert not (case.options.output/'maxillary_mask.nii.gz').exists()


def test_empty_review_abstains_instead_of_selecting_another_region(tmp_path,monkeypatch):
    case,mask=make_case(tmp_path)
    monkeypatch.setattr(agents.MaxillaryMaskReviewerAgent,'run',lambda *args:(payload(),dict(response_id='r'),[]))
    approved,filtered,audit=agents.review_maxillary_mask(case,CaseSelection(PROPOSALS),mask,object())
    # A silent reviewer cannot erase a segmentation: both sides stay, flagged.
    assert [s['side'] for s in approved.selections]==['left','right'] and np.array_equal(filtered,mask)
    assert [f['side'] for f in audit['flagged_sides']]==['left','right']


def test_reviewer_removes_a_side_only_when_it_names_a_different_structure(tmp_path,monkeypatch):
    case,mask=make_case(tmp_path)
    answer=payload(verdict(),verdict('right',2,structure='non_maxillary',decision='reject',contamination=['nasal_cavity']))
    monkeypatch.setattr(agents.MaxillaryMaskReviewerAgent,'run',lambda *args:(answer,dict(response_id='r'),[]))
    approved,filtered,audit=agents.review_maxillary_mask(case,CaseSelection(PROPOSALS),mask,object())
    assert [s['side'] for s in approved.selections]==['left'] and not np.any(filtered==2)
    assert audit['rejected_sides']==['right'] and audit['flagged_sides']==[]


def test_uncertain_coronal_review_gets_one_second_look_with_other_planes(tmp_path,monkeypatch):
    from sinus_vlm import vlm
    case,mask=make_case(tmp_path);calls=[]
    def request(config,prompt,images,**kwargs):
        calls.append((prompt,[p.name for p in images]))
        if len(calls)==1:
            return json.dumps(payload(verdict(),verdict('right',2,decision='uncertain',structure='uncertain'))),dict(response_id='r1')
        assert 'second look' in prompt
        return json.dumps(payload(verdict(),verdict('right',2))),dict(response_id='r2')
    monkeypatch.setattr(vlm,'_request_model',request)
    selected,filtered,audit=agents.review_maxillary_mask(case,CaseSelection(PROPOSALS,dict(response_id='identifier')),mask,object())
    assert len(calls)==2 and all(n.startswith('mask_coronal') or n=='candidate.png' for n in calls[0][1])
    assert any(n.startswith('mask_supplementary') for n in calls[1][1])
    assert audit['accepted_sides']==['left','right'] and audit['view_policy']['reviewer'].startswith('uncertain_verdict')
    assert selected.provenance['response_ids']==['identifier','r1','r2']
    request_record=json.loads((case.options.output/'agent_review/request.json').read_text(encoding='utf-8'))
    assert request_record['view_policy']['escalated'] and request_record['view_policy']['supplementary_images']


def test_confident_coronal_review_never_sends_other_planes(tmp_path,monkeypatch):
    from sinus_vlm import vlm
    case,mask=make_case(tmp_path);calls=[]
    def request(config,prompt,images,**kwargs):
        calls.append([p.name for p in images])
        return json.dumps(payload(verdict(),verdict('right',2))),dict(response_id='r1')
    monkeypatch.setattr(vlm,'_request_model',request)
    agents.review_maxillary_mask(case,CaseSelection(PROPOSALS),mask,object())
    assert len(calls)==1 and not any('supplementary' in n for n in calls[0])


def test_a_malformed_review_keeps_both_sides_and_flags_them(tmp_path,monkeypatch):
    """Seen in the DeepSeek run: 'Reviewer ID is invalid or duplicated' used to fail the whole case."""
    case,mask=make_case(tmp_path)
    for answer in (payload(verdict(),verdict('right',1)),                         # the same ID for both sides
                   payload(verdict(),verdict('right',99)),                        # an ID that does not exist
                   dict(verdicts=[verdict(),verdict('right',2),verdict()],limitations='')):
        monkeypatch.setattr(agents.MaxillaryMaskReviewerAgent,'run',lambda *args,answer=answer:(answer,dict(response_id='r'),[]))
        approved,filtered,audit=agents.review_maxillary_mask(case,CaseSelection(PROPOSALS),mask,object())
        assert [s['side'] for s in approved.selections]==['left','right'] and np.array_equal(filtered,mask)
        assert [f['side'] for f in audit['flagged_sides']]==['left','right'] and audit['reviewer_answer_unusable']
