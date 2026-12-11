import json
from pathlib import Path

import pytest

from sinus_vlm import conversation,config,physician_memory as memory,vlm
from sinus_vlm.quality import sha256_file
from sinus_vlm.doctor_iterations import current_revision
from test_doctor_iterations import result


def cfg(tmp_path,model='vision-one',key='fake-conversation-key'):
    path=tmp_path/'api.json'
    path.write_text(json.dumps(dict(api_key=key,base_url='https://example.invalid/v1',model=model,provider='custom',
                                   api_format='chat-completions',json_mode=True,timeout=180)),encoding='utf-8')
    return path


def decision(status='propose',**kw):
    d=dict(status=status,message='将患者左侧当前层边界收紧，请检查预览。',side='left',option='tight',
           z_start=9,z_end=9,context='partial_volume')
    if status!='propose':d.update(side=None,option=None,z_start=None,z_end=None,message='请说明患者侧别和作用范围。')
    d.update(kw);return d


def test_instruction_preview_confirmation_and_redacted_history(tmp_path,monkeypatch):
    directory,ct=result(tmp_path);path=cfg(tmp_path)
    monkeypatch.setattr(memory,'MEMORY_ROOT',tmp_path/'memory')
    seen=[]
    def request(c,prompt,images,**kw):
        assert c.api_key=='fake-conversation-key'
        assert 'fake-conversation-key' not in prompt
        assert all(p.is_file() for p in images)
        assert '"current_axial_index": 9' in prompt
        seen.append(c.model)
        return json.dumps(decision(message='执行收紧 fake-conversation-key')),{'model':c.model}
    monkeypatch.setattr(vlm,'_request_model',request)
    old=sha256_file(directory/'maxillary_mask.nii.gz')
    turn=conversation.submit_instruction(directory,ct,'dr_test','左侧当前层收紧，误粘贴 fake-conversation-key',path,
                                          allow_upload=True,current_axial_index=9)
    assert turn['status']=='awaiting_confirmation' and turn['proposal']['changed_voxels']>0
    assert memory.snapshot('dr_test')['event_count']==0
    assert current_revision(directory,'dr_test')['current_revision_id']=='baseline'
    with pytest.raises(ValueError,match='确认'):
        conversation.confirm_turn(directory,ct,'dr_test',turn['turn_id'])
    conversation.confirm_turn(directory,ct,'dr_test',turn['turn_id'],confirmed=True)
    assert memory.snapshot('dr_test')['event_count']==1 and seen==['vision-one']
    assert sha256_file(directory/'maxillary_mask.nii.gz')==old
    assert conversation.read_turns(directory,'dr_test')[-1]['status']=='committed'
    for f in directory.rglob('*.json*'):
        assert 'fake-conversation-key' not in f.read_text(encoding='utf-8')


@pytest.mark.parametrize('status',['clarify','out_of_scope'])
def test_clarifications_and_unsupported_requests_do_not_edit_or_learn(tmp_path,monkeypatch,status):
    directory,ct=result(tmp_path);path=cfg(tmp_path)
    monkeypatch.setattr(memory,'MEMORY_ROOT',tmp_path/'memory')
    monkeypatch.setattr(vlm,'_request_model',lambda *a,**kw:(json.dumps(decision(status)),{}))
    turn=conversation.submit_instruction(directory,ct,'dr_test','这里不对，请修正',path,allow_upload=True,current_axial_index=9)
    assert turn['status']==status and turn['proposal'] is None
    assert memory.snapshot('dr_test')['event_count']==0
    assert current_revision(directory,'dr_test')['current_revision_id']=='baseline'


@pytest.mark.parametrize('changes',[{'option':'python_exec'},{'z_start':True},{'z_end':999},{'side':'right'}])
def test_invalid_interpretations_are_audited_without_changing_mask(tmp_path,monkeypatch,changes):
    directory,ct=result(tmp_path);path=cfg(tmp_path)
    monkeypatch.setattr(memory,'MEMORY_ROOT',tmp_path/'memory')
    monkeypatch.setattr(vlm,'_request_model',lambda *a,**kw:(json.dumps(decision(**changes)),{}))
    with pytest.raises(ValueError):
        conversation.submit_instruction(directory,ct,'dr_test','收紧边界',path,allow_upload=True,current_axial_index=9)
    turn=conversation.read_turns(directory,'dr_test')[-1]
    assert turn['status']=='failed'
    assert Path(turn['log_directory'],'run.json').is_file()
    assert memory.snapshot('dr_test')['event_count']==0


def test_each_turn_rereads_local_json_model_and_requires_upload_consent(tmp_path,monkeypatch):
    directory,ct=result(tmp_path);path=cfg(tmp_path)
    monkeypatch.setattr(memory,'MEMORY_ROOT',tmp_path/'memory')
    seen=[]
    def request(c,*a,**kw):
        seen.append((c.model,c.api_key));return json.dumps(decision('clarify')),{}
    monkeypatch.setattr(vlm,'_request_model',request)
    with pytest.raises(ValueError,match='允许'):
        conversation.submit_instruction(directory,ct,'dr_test','修正',path)
    conversation.submit_instruction(directory,ct,'dr_test','修正',path,allow_upload=True,current_axial_index=9)
    cfg(tmp_path,'vision-two','fake-new-conversation-key')
    conversation.submit_instruction(directory,ct,'dr_test','左侧',path,allow_upload=True,current_axial_index=9)
    assert seen==[('vision-one','fake-conversation-key'),('vision-two','fake-new-conversation-key')]


def test_concurrent_revision_during_model_request_cannot_generate_stale_preview(tmp_path,monkeypatch):
    from sinus_vlm import doctor_iterations as iterations
    directory,ct=result(tmp_path);path=cfg(tmp_path)
    monkeypatch.setattr(memory,'MEMORY_ROOT',tmp_path/'memory')
    def request(*args,**kw):
        p=iterations.prepare_iteration(directory,ct,'dr_test',side='left',option='keep',z_start=9,z_end=9)
        iterations.commit_iteration(directory,ct,'dr_test',p['proposal_id'],p['proposal_token'],confirmed=True)
        return json.dumps(decision()),{}
    monkeypatch.setattr(vlm,'_request_model',request)
    with pytest.raises(ValueError,match='版本已改变'):
        conversation.submit_instruction(directory,ct,'dr_test','左侧当前层收紧',path,allow_upload=True,current_axial_index=9)
    assert conversation.read_turns(directory,'dr_test')[-1]['status']=='failed'


def coronal(**kw):
    d=dict(status='propose',message='将患者左侧当前冠状层边界收紧，请检查预览。',side='left',option='tight',
           plane='coronal',start=10,end=10,context='partial_volume')
    d.update(kw);return d


def test_coronal_current_slice_is_the_default_view_and_range(tmp_path,monkeypatch):
    directory,ct=result(tmp_path);path=cfg(tmp_path)
    monkeypatch.setattr(memory,'MEMORY_ROOT',tmp_path/'memory')
    calls=[]
    def request(c,prompt,images,**kw):
        calls.append([p.name for p in images])
        assert '"current_coronal_index": 10' in prompt and kw['output_schema'] is conversation.SCHEMA
        return json.dumps(coronal()),{'response_id':'c1'}
    monkeypatch.setattr(vlm,'_request_model',request)
    turn=conversation.submit_instruction(directory,ct,'dr_test','左侧当前层收紧',path,allow_upload=True,
                                          current_coronal_index=10,current_axial_index=9)
    assert calls==[['left_current.png']] and not turn['view_policy']['escalated']
    proposal=turn['proposal']
    assert proposal['plane']=='coronal' and (proposal['start'],proposal['end'])==(10,10) and 'z_start' not in proposal
    assert turn['status']=='awaiting_confirmation' and proposal['changed_voxels']>0


def test_model_may_ask_once_for_axial_and_sagittal_views(tmp_path,monkeypatch):
    directory,ct=result(tmp_path);path=cfg(tmp_path)
    monkeypatch.setattr(memory,'MEMORY_ROOT',tmp_path/'memory')
    calls=[]
    def request(c,prompt,images,**kw):
        calls.append([p.name for p in images])
        if len(calls)==1:
            return json.dumps(dict(coronal(status='clarify',side=None,option=None,plane=None,start=None,end=None,
                                           message='需要轴位确认'),need_other_planes=True)),{}
        assert 'second look' in prompt
        return json.dumps(coronal()),{}
    monkeypatch.setattr(vlm,'_request_model',request)
    turn=conversation.submit_instruction(directory,ct,'dr_test','左侧收紧',path,allow_upload=True,current_coronal_index=10)
    assert calls==[['left_current.png'],['left_current.png','left_supplementary.png']]
    assert turn['view_policy']['escalated'] and turn['status']=='awaiting_confirmation'


def test_coronal_range_outside_mask_is_rejected(tmp_path,monkeypatch):
    directory,ct=result(tmp_path);path=cfg(tmp_path)
    monkeypatch.setattr(memory,'MEMORY_ROOT',tmp_path/'memory')
    monkeypatch.setattr(vlm,'_request_model',lambda *a,**kw:(json.dumps(coronal(start=20,end=22)),{}))
    with pytest.raises(ValueError,match='range'):
        conversation.submit_instruction(directory,ct,'dr_test','左侧收紧',path,allow_upload=True,current_coronal_index=10)
