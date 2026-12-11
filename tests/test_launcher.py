import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from sinus_vlm import launcher


def setup(tmp_path,monkeypatch):
    (tmp_path/'app.py').write_text('# synthetic UI',encoding='utf-8')
    monkeypatch.setattr(launcher,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(launcher,'_free_port',lambda preferred:preferred)
    return tmp_path


def test_hidden_ui_launch_records_readiness_and_reuses_existing_instance(tmp_path,monkeypatch):
    root=setup(tmp_path,monkeypatch);spawn=[];browser=[]
    monkeypatch.setattr(launcher.subprocess,'Popen',lambda args,**kwargs:
        (spawn.append((args,kwargs)) or SimpleNamespace(pid=12345,poll=lambda:None)))
    monkeypatch.setattr(launcher,'_healthy',lambda url:True)
    monkeypatch.setattr(launcher,'_pid_running',lambda pid:pid==12345)
    monkeypatch.setattr(launcher.webbrowser,'open',lambda url,**kwargs:(browser.append(url) or True))
    first=launcher.start_interface()
    second=launcher.start_interface()
    assert not first['reused'] and second['reused'] and len(spawn)==1
    assert browser==[first['url'],first['url']]
    assert spawn[0][1]['cwd']==str(root)
    assert '--server.headless' in spawn[0][0]
    assert json.loads((root/'results'/'ui_service'/'instance.json').read_text())['status']=='ready'


def test_failed_ui_process_keeps_json_and_console_log(tmp_path,monkeypatch):
    root=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(launcher.subprocess,'Popen',lambda *a,**k:SimpleNamespace(pid=12345,poll=lambda:1))
    monkeypatch.setattr(launcher.webbrowser,'open',lambda *a,**k:pytest.fail('Never open failed server'))
    with pytest.raises(RuntimeError,match='日志目录'):launcher.start_interface()
    state=json.loads((root/'results'/'ui_service'/'instance.json').read_text(encoding='utf-8'))
    assert state['status']=='failed'
    assert (Path(state['log_directory'])/'server.log').exists()
    assert (Path(state['log_directory'])/'service.json').exists()


def test_occupied_default_port_is_not_assumed_to_be_our_interface(tmp_path,monkeypatch):
    setup(tmp_path,monkeypatch)
    monkeypatch.setattr(launcher,'_free_port',lambda preferred:8502)
    monkeypatch.setattr(launcher.subprocess,'Popen',lambda *a,**k:SimpleNamespace(pid=123,poll=lambda:None))
    monkeypatch.setattr(launcher,'_healthy',lambda url:True)
    result=launcher.start_interface(open_browser=False)
    assert result['url']=='http://127.0.0.1:8502' and not result['reused']


def test_browser_failure_does_not_stop_a_healthy_interface(tmp_path,monkeypatch):
    setup(tmp_path,monkeypatch)
    monkeypatch.setattr(launcher.subprocess,'Popen',lambda *a,**k:SimpleNamespace(pid=123,poll=lambda:None))
    monkeypatch.setattr(launcher,'_healthy',lambda url:True)
    def unavailable(*args,**kwargs):raise OSError('No browser available')
    monkeypatch.setattr(launcher.webbrowser,'open',unavailable)
    result=launcher.start_interface()
    assert result['status']=='ready' and result['browser_opened'] is False


def test_updated_code_replaces_the_running_interface_instead_of_reusing_the_old_one(tmp_path,monkeypatch):
    root=setup(tmp_path,monkeypatch);spawn=[];stopped=[]
    (root/'sinus_vlm').mkdir();module=root/'sinus_vlm'/'x.py';module.write_text('A=1',encoding='utf-8')
    monkeypatch.setattr(launcher.subprocess,'Popen',lambda args,**kwargs:
        (spawn.append(args) or SimpleNamespace(pid=12345+len(spawn),poll=lambda:None)))
    monkeypatch.setattr(launcher,'_healthy',lambda url:True)
    monkeypatch.setattr(launcher,'_pid_running',lambda pid:pid not in stopped and pid is not None)
    monkeypatch.setattr(launcher,'_stop',lambda pid:stopped.append(pid))
    monkeypatch.setattr(launcher.webbrowser,'open',lambda url,**kwargs:True)
    first=launcher.start_interface()
    assert launcher.start_interface()['reused'] and not stopped                 # same code: reuse
    module.write_text('A=2  # updated',encoding='utf-8')
    third=launcher.start_interface()
    assert stopped==[first['pid']] and not third['reused'] and third['replaced_older_server'] and len(spawn)==2
    assert third['code_version']!=first['code_version']
    fourth=launcher.start_interface(restart=True)                               # explicit restart
    assert stopped==[first['pid'],third['pid']] and not fourth['reused']
