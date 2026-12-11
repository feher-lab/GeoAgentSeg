import nibabel as nib
import numpy as np
import json
import re
from pathlib import Path
from streamlit.testing.v1 import AppTest

from sinus_vlm import local_interface,config,profiles,jobs,physician_memory as memory,vlm,conversation
from test_doctor_iterations import result
from test_conversation import cfg,decision
from ui_helpers import pick_local_file,make_account,sign_in


ROOT=Path(__file__).resolve().parents[1]


def isolate(tmp_path,monkeypatch):
    monkeypatch.setattr(local_interface,'SETTINGS_FILE',tmp_path/'interface.json')
    monkeypatch.setattr(config,'DEFAULT_CONFIG',tmp_path/'api.json')
    monkeypatch.setattr(profiles,'DEFAULT_PROFILES_ROOT',tmp_path/'profiles')
    monkeypatch.setattr(memory,'MEMORY_ROOT',tmp_path/'memory')
    monkeypatch.setattr(jobs,'RESULTS_ROOT',tmp_path/'results')
    make_account(tmp_path,monkeypatch)


def enter(app,path=None):
    """Sign in; the model file in the config folder is loaded without any choice."""
    sign_in(app)
    assert not app.exception
    return app


CJK=re.compile(r'[\u4e00-\u9fff]')


def visible_text(app):
    items=[w.label for w in app.button]+[w.label for w in app.checkbox]+[c.value for c in app.caption]
    items+=[m.value for m in app.markdown]+[getattr(h,'body','') for h in app.get('html')]
    return [str(x) for x in items]


def consent(app):
    next(w for w in app.checkbox if w.label=='Allow sending images and text to the model').check().run(timeout=30)
    return app


def say(app,text):
    app.chat_input[0].set_value(text).run(timeout=30)
    assert not app.exception
    return app




def test_workbench_is_english_3d_and_conversation_only(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch);path=cfg(tmp_path)
    from sinus_vlm.ui import interaction
    def forbidden(*a,**kw):raise AssertionError('Rendering must not call an API')
    monkeypatch.setattr(vlm,'_request_model',forbidden)
    directory,ct=result(tmp_path)
    monkeypatch.setattr(interaction,'list_jobs',lambda:[dict(id='old_job',status='completed',
        job_dir=str(tmp_path),result_dir=str(directory),request=dict(ct=str(ct),intensity_offset=0))])
    shown=[]
    monkeypatch.setattr(interaction,'render_3d',lambda mask_path,**kw:shown.append(mask_path))
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    enter(app,path)
    assert not app.exception and len(app.chat_input)==1
    assert not app.text_area and not app.tabs and not app.get('plotly_chart')
    assert not any(w.label in ('视觉模型','模型公司 / 服务商','Task history') for w in app.selectbox)
    assert shown==[None] and 'old_job' not in str(app)
    assert not app.selectbox and any('vision-one' in c.value for c in app.caption)
    assert any('side-user' in str(getattr(h,'body','')) and 'dr_a' in str(getattr(h,'body','')) for h in app.get('html'))
    assert not any(CJK.search(t) for t in visible_text(app))
    assert not any('report' in w.label.lower() for w in app.get('download_button'))
    assert 'fake-conversation-key' not in str(app)


def test_conversation_starts_segmentation_reports_and_applies_a_multi_agent_edit(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch);path=cfg(tmp_path);directory,ct=result(tmp_path)
    from sinus_vlm.ui import interaction
    from test_assistant import REPLIES,fake_model
    (tmp_path/'job.json').write_text(json.dumps(dict(id='job1',status='completed',result_dir=str(directory))))
    row=dict(job_dir=str(tmp_path),id='job1',status='completed',result_dir=str(directory),
             request=dict(ct=str(ct),intensity_offset=0,user_instruction='start'))
    launched=[]
    monkeypatch.setattr(interaction,'list_jobs',lambda:[row])
    monkeypatch.setattr(interaction,'launch_job',lambda request:launched.append(request) or Path(row['job_dir']))
    monkeypatch.setattr(interaction,'read_job',lambda path:row)
    proposals=[]
    monkeypatch.setattr(interaction,'render_3d',lambda mask_path,**kw:proposals.append(kw.get('proposal_mask')))
    replies=dict(REPLIES)
    replies['CLINICAL REPORTING AGENT']=('Findings. The left maxillary sinus air space was segmented. '
                                         'Impression. Automatic segmentation complete; please review.')
    calls=[]
    monkeypatch.setattr(vlm,'_request_model',fake_model(replies,calls))
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    enter(app,path)
    pick_local_file(app,'workspace_ct_path','Choose CT',ct)
    # everything is allowed by default; the user can untick it
    assert all(w.value for w in app.checkbox if w.label.startswith(('Allow','Run scripts')))
    next(w for w in app.checkbox if w.label=='Allow sending images and text to the model').uncheck().run(timeout=30)
    say(app,'start')
    # blocked: the guide answers in the conversation (the message is kept, the cause and the step are given)
    said=[md.value for m in app.chat_message for md in m.markdown]
    assert not launched and 'start' in said and any('Allow sending' in t and 'not allowed yet' in t for t in said)
    consent(app)
    say(app,'who are u')                                   # not a command: answered, never executed
    assert not launched and any('I am SinusSegAgent' in md.value for m in app.chat_message for md in m.markdown)
    next(w for w in app.checkbox if w.label=='Allow sending images and text to the model').uncheck().run(timeout=30)
    say(app,'hello there')
    assert not launched
    say(app,'why does it not start?')
    assert not launched and sum('not allowed yet' in md.value for m in app.chat_message for md in m.markdown)==3
    consent(app)
    say(app,'start')
    assert len(launched)==1 and launched[0].user_instruction==interaction.DEFAULT_INSTRUCTION and not launched[0].ground_truth_file
    assert [h for h,_,_ in calls]==['CLINICAL REPORTING AGENT']
    assert any('Clinical summary' in str(getattr(h,'body','')) for h in app.get('html'))
    say(app,'Pull in the back of the left sinus a little')
    assert conversation.read_turns(directory,'dr_a')[-1]['status']=='awaiting_confirmation'
    assert proposals[-1] and proposals[-1].endswith('mask.nii.gz')
    assert memory.snapshot('dr_a')['event_count']==0
    next(w for w in app.button if w.label=='Apply change').click().run(timeout=30)
    assert not app.exception and memory.snapshot('dr_a')['event_count']==1
    assert conversation.read_turns(directory,'dr_a')[-1]['status']=='committed'
    from sinus_vlm.doctor_iterations import current_revision
    assert current_revision(directory,'dr_a')['current_revision_id']!='baseline'
    say(app,'undo')
    assert current_revision(directory,'dr_a')['current_revision_id']=='baseline'
    assert any(md.value=='Pull in the back of the left sinus a little' for m in app.chat_message for md in m.markdown)
    # saving files is a conversation request: no model call, files on disk, a card with downloads
    before=len(calls)
    say(app,'save the left sinus as nrrd and stl')
    from sinus_vlm import exports
    saved=sorted(p.name for p in exports.ROOT.rglob('*') if p.is_file())
    assert len(calls)==before and len(saved)==2 and saved[0].endswith('_left_maxillary.stl') and saved[1].endswith('_maxillary_mask_left.nrrd')
    assert any('I saved 2 files' in md.value for m in app.chat_message for md in m.markdown)
    assert sorted(w.label for w in app.get('download_button') if w.label.startswith('Download '))==['Download NRRD','Download STL']
    assert not any(CJK.search(t) for t in visible_text(app))


def test_invalid_local_json_cannot_enable_request_or_expose_credentials(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch)
    path=tmp_path/'api.json';path.write_text('{invalid: "fake-should-not-display"}',encoding='utf-8')
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    enter(app,path)
    assert not app.exception and not app.chat_input
    assert any('api.json' in c.value for c in app.caption) and any(w.label=='Check again' for w in app.button)
    assert 'fake-should-not-display' not in str(app)


def test_models_are_the_json_files_in_the_models_folder_and_the_administrator_switches_with_one_click(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch);path=cfg(tmp_path)
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    enter(app)
    # one model file -> used directly: no picker, no browser, no dropdown
    assert app.chat_input and not app.selectbox and not app.radio
    assert app.session_state.interface_config_path==str(path.resolve())
    assert not any('Choose' in w.label and 'model' in w.label.lower() for w in app.button)
    consent(app)
    app.session_state.interaction_current_job='old-session-job'
    # a second JSON dropped into the folder appears by itself
    other=path.with_name('other.json')
    other.write_text(path.read_text(encoding='utf-8').replace('vision-one','vision-two'),encoding='utf-8')
    broken=path.with_name('broken.json');broken.write_text(path.read_text(encoding='utf-8').replace('vision-one','填写视觉模型ID'),encoding='utf-8')
    app.run(timeout=30)
    switch=next(w for w in app.radio if w.key=='model_switch')
    assert len(switch.options)==2 and any('placeholder' in c.value and 'broken.json' in c.value for c in app.caption)
    switch.set_value(str(other.resolve())).run(timeout=30)
    assert not app.exception and app.chat_input
    assert app.session_state.interface_config_path==str(other.resolve())
    assert app.session_state.get('interaction_current_job')=='old-session-job'
    assert next(w for w in app.checkbox if w.label=='Allow sending images and text to the model').value   # stays allowed
    from sinus_vlm import oplog
    shared=''.join(p.read_text(encoding='utf-8') for p in oplog.ROOT.glob('*.jsonl'))
    assert '"model_changed"' in shared and '"session_opened"' in shared and 'vision-two' in shared
    assert '"user": "dr_a"' in shared and 'fake-conversation-key' not in shared
    assert list(oplog.ROOT.glob('*.log'))


def test_without_a_model_file_the_page_says_where_to_put_one(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch)
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    enter(app)
    assert not app.chat_input and [w.label for w in app.button if w.label=='Check again']
    assert any('models' in str(getattr(h,'body','')) for h in app.get('html'))




def test_json_becoming_invalid_blocks_workspace_without_reusing_another_file(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch);path=cfg(tmp_path)
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    enter(app,path)
    path.write_text('{}',encoding='utf-8')
    app.run(timeout=30)
    assert not app.exception and not app.chat_input
    assert any('api.json' in c.value for c in app.caption) and any(w.label=='Check again' for w in app.button)


def test_ct_in_any_project_subfolder_is_listed_and_chosen_with_one_click(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch);cfg(tmp_path)
    from sinus_vlm.ui import interaction
    project=tmp_path/'project';ct=project/'OA-CT'/'PhantomCT.nii';ct.parent.mkdir(parents=True);ct.write_bytes(b'x')
    (project/'NasalSeg'/'images').mkdir(parents=True);(project/'NasalSeg'/'images'/'P001_img.nrrd').write_bytes(b'x')
    monkeypatch.setattr(interaction,'PROJECT_ROOT',project)
    interaction._project_images.clear()
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    enter(app)
    box=next(w for w in app.selectbox if w.key=='project_ct')
    assert [Path(p).name for p in box.options]==['P001_img.nrrd','PhantomCT.nii']
    box.set_value(str(ct.resolve())).run(timeout=30)
    assert not app.exception and app.session_state.workspace_ct_path==str(ct.resolve())
    assert any('PhantomCT.nii' in c.value for c in app.caption)



def test_no_sign_in_the_workstation_opens_directly_and_the_name_can_be_changed(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch);cfg(tmp_path)
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    assert not app.exception and app.chat_input                         # straight to the workstation
    assert not any(w.label in ('Username','Password') for w in app.text_input)
    assert not any(w.label in ('Sign in','Sign out') for w in app.button)
    name=next(w for w in app.text_input if w.key=='operator_field')
    assert name.value=='dr_a'
    name.set_value('dr_gao').run(timeout=30)
    assert app.session_state.operator=='dr_gao' and any('dr_gao' in str(getattr(h,'body','')) for h in app.get('html'))
    next(w for w in app.text_input if w.key=='operator_field').set_value('bad name!').run(timeout=30)
    assert app.session_state.operator=='dr_gao' and app.error                    # an invalid name changes nothing
    from sinus_vlm import local_interface,oplog
    assert local_interface.load_settings(discover_default=False)['doctor_id']=='dr_gao'
    assert '"name_changed"' in ''.join(p.read_text(encoding='utf-8') for p in oplog.ROOT.glob('*.jsonl'))



def test_free_questions_use_a_confirmed_script_or_the_web_tool_and_identity_output_stays_local(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch);path=cfg(tmp_path)
    from sinus_vlm.ui import interaction
    from sinus_vlm.assistant import web
    ct=tmp_path/'scan.nii.gz'
    image=nib.Nifti1Image(np.zeros((6,6,4),np.int16),np.eye(4));image.header.set_xyzt_units('mm');image.header['descrip']=b'DOE^JANE';nib.save(image,ct)
    prompts=[]
    def model(config,prompt,images=(),**kwargs):
        prompts.append(prompt)
        if prompt.startswith('SCRIPT AGENT of'):
            return "```python\nprint('name:', read_header().get('descrip'))\n```",{}
        return 'The file says DOE^JANE.',{}
    monkeypatch.setattr(vlm,'_request_model',model)
    monkeypatch.setattr(web,'search',lambda config,question,**kw:dict(text='Guidelines say X.',sources=[dict(url='https://a.org',title='A')],route='openai',query=question))
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    pick_local_file(app,'workspace_ct_path','Choose CT',ct)
    next(w for w in app.checkbox if w.label=='Run scripts without asking').uncheck().run(timeout=30)        # ask before running, for this test
    next(w for w in app.checkbox if w.label=='Allow web search for general questions').uncheck().run(timeout=30)
    say(app,"what is the patient's name?")
    assert len(prompts)==1 and 'installed_packages' in prompts[0]           # the model was told about this environment
    assert any(w.label=='Run script' for w in app.button) and any("read_header()" in c.value for c in app.code)
    next(w for w in app.button if w.label=='Run script').click().run(timeout=60)
    assert not app.exception and len(prompts)==1                             # identity output is NOT sent back to the model
    assert any('name: DOE^JANE' in c.value for c in app.code)
    assert any('shown on this computer only' in md.value for m in app.chat_message for md in m.markdown)
    say(app,'how many slices does this CT have?')
    next(w for w in app.button if w.label=='Cancel').click().run(timeout=30)
    assert any('the script was not run.' in md.value for m in app.chat_message for md in m.markdown)
    say(app,'look up the latest guideline for chronic sinusitis')
    assert any('web search is switched off' in md.value for m in app.chat_message for md in m.markdown)
    next(w for w in app.checkbox if w.label=='Allow web search for general questions').check().run(timeout=30)
    say(app,'look up the latest guideline for chronic sinusitis')
    assert any('Guidelines say X.' in md.value for m in app.chat_message for md in m.markdown)
    assert any('https://a.org' in str(getattr(h,'body','')) for h in app.get('html'))
    from sinus_vlm import oplog
    shared=''.join(p.read_text(encoding='utf-8') for p in oplog.ROOT.glob('*.jsonl'))
    assert '"script_run"' in shared and '"script_cancelled"' in shared and '"web_search"' in shared and 'DOE^JANE' not in shared



def test_by_default_a_script_runs_at_once_and_web_search_is_on(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch);cfg(tmp_path)
    from sinus_vlm.assistant import web
    ct=tmp_path/'scan.nii.gz'
    image=nib.Nifti1Image(np.zeros((6,6,4),np.int16),np.eye(4));image.header.set_xyzt_units('mm');nib.save(image,ct)
    def model(config,prompt,images=(),**kwargs):
        return ("```python\nprint('slices:', load_ct()[0].shape[2])\n```" if prompt.startswith('SCRIPT AGENT of') else 'It has 4 slices.'),{}
    monkeypatch.setattr(vlm,'_request_model',model)
    monkeypatch.setattr(web,'search',lambda config,question,**kw:dict(text='Found it.',sources=[],route='openai',query=question))
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    pick_local_file(app,'workspace_ct_path','Choose CT',ct)
    say(app,'how many slices does this CT have?')
    assert not any(w.label=='Run script' for w in app.button)                 # no confirmation step
    assert any('It has 4 slices.' in md.value for m in app.chat_message for md in m.markdown)
    say(app,'look up the latest sinusitis guideline')
    assert any('Found it.' in md.value for m in app.chat_message for md in m.markdown)
