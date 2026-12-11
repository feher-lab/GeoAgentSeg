"""CMD flags, credentials and startup records, without paid requests."""
import json
from pathlib import Path
import pytest
from sinus_vlm import cli,vlm


@pytest.fixture(autouse=True)
def isolate(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,'DEFAULT_CONFIG',tmp_path/'not-configured.json')
    monkeypatch.setattr(cli,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(vlm,'post_json',lambda *a,**k:pytest.fail('CLI tests cannot call a real API'))


def test_cmd_provider_model_and_direct_key_are_memory_only(tmp_path,monkeypatch,capsys):
    seen={}
    def run(*args,**kwargs):
        seen.update(args=args,kwargs=kwargs)
        return dict(status='synthetic',echo='fake-command-key')
    monkeypatch.setattr(cli,'run',run)
    output=tmp_path/'out'
    assert cli.main(['--ct','ct.nii','--out',str(output),'--provider','openai','--model','chosen-vision',
        '--api-key','fake-command-key','--allow-upload'])==0
    cfg=seen['kwargs']['api_config']
    assert cfg.api_key=='fake-command-key' and cfg.model=='chosen-vision' and cfg.provider=='openai'
    assert cfg.base_url=='https://api.openai.com/v1'
    text=capsys.readouterr();assert 'fake-command-key' not in text.out+text.err
    assert not output.exists() # The CLI never creates temporary key configs.


@pytest.mark.parametrize('provider,expected,protocol',[('claude','anthropic','anthropic-messages'),
    ('gemini','google','gemini-generate-content'),('qwen','qwen','chat-completions')])
def test_company_presets_and_aliases(provider,expected,protocol):
    args=cli.build_parser([]).parse_args(['--provider',provider,'--model','vision-id','--api-key','fake-key'])
    cfg=cli.resolve_api_config(args)
    assert cfg.provider==expected and cfg.api_format==protocol


def test_key_file_and_hidden_input(tmp_path,monkeypatch):
    key=tmp_path/'key.txt';key.write_text('fake-file-key\n',encoding='utf-8')
    args=cli.build_parser([]).parse_args(['--provider','openai','--api-key-file',str(key)])
    assert cli.resolve_api_config(args).api_key=='fake-file-key'
    monkeypatch.setattr(cli.getpass,'getpass',lambda _: 'fake-hidden-key')
    args=cli.build_parser([]).parse_args(['--provider','openai','--prompt-key'])
    assert cli.resolve_api_config(args).api_key=='fake-hidden-key'


def test_cross_company_requires_its_own_key(tmp_path):
    p=tmp_path/'config.json';p.write_text(json.dumps(dict(provider='openai',api_key='fake-old-key',
        model='vision',base_url='https://api.openai.com/v1')),encoding='utf-8')
    args=cli.build_parser([]).parse_args(['--config',str(p),'--provider','claude'])
    with pytest.raises(ValueError,match='explicit new key'):cli.resolve_api_config(args)


@pytest.mark.parametrize('flag',['--list-providers','--list-agents','--show-workflow'])
def test_inspection_needs_no_ct_key_or_api(flag,capsys):
    assert cli.main([flag])==0
    assert isinstance(json.loads(capsys.readouterr().out),dict)


def test_runtime_error_retains_startup_json_and_hides_key(tmp_path,monkeypatch,capsys):
    def fail(*a,**k):raise RuntimeError('echo fake-command-key')
    monkeypatch.setattr(cli,'run',fail)
    out=tmp_path/'failed'
    with pytest.raises(SystemExit) as caught:
        cli.main(['--ct','ct.nii','--out',str(out),'--provider','openai','--api-key','fake-command-key','--allow-upload'])
    assert caught.value.code==1
    captured=capsys.readouterr();assert 'fake-command-key' not in captured.out+captured.err
    record=json.loads((out/'logs'/'startup_error.json').read_text())
    assert record['status']=='failed' and 'fake-command-key' not in json.dumps(record)


def test_bad_argparse_never_echoes_direct_key(tmp_path,capsys):
    with pytest.raises(SystemExit):
        cli.main(['--out',str(tmp_path/'invalid'),'--api-key','fake-command-key','--unknown','fake-command-key'])
    captured=capsys.readouterr();assert 'fake-command-key' not in captured.out+captured.err


def test_workflow_flag_reaches_pipeline(tmp_path,monkeypatch):
    seen={}
    def run(*a,**kwargs):seen.update(kwargs);return {}
    monkeypatch.setattr(cli,'run',run)
    assert cli.main(['--ct','ct.nii','--mode','prepare','--workflow','config/workflow.example.json','--out',str(tmp_path/'out')])==0
    assert seen['workflow_file']=='config/workflow.example.json' and seen['api_config'] is None


def test_saved_gui_profile_and_role_override_reach_pipeline(tmp_path,monkeypatch,capsys):
    from sinus_vlm import profiles
    monkeypatch.setattr(profiles,'DEFAULT_PROFILES_ROOT',tmp_path/'profiles')
    main=profiles.save_profile('主模型','openai','fake-main-key','https://api.openai.com/v1','main-vision')
    review=profiles.save_profile('复核模型','anthropic','fake-review-key','https://api.anthropic.com/v1','review-vision')
    seen={}
    def run(*a,**kwargs):seen.update(kwargs);return {}
    monkeypatch.setattr(cli,'run',run)
    assert cli.main(['--ct','ct.nii','--out',str(tmp_path/'out'),'--profile','主模型',
                     '--role-model','anatomy_review=复核模型','--allow-upload'])==0
    assert seen['api_config'].api_key=='fake-main-key' and seen['api_config'].model=='main-vision'
    assert seen['role_models']=={'anatomy_review':review['config_path']}
    assert 'fake-' not in capsys.readouterr().out
    assert cli.main(['--list-profiles'])==0
    listed=capsys.readouterr().out
    assert '主模型' in listed and '复核模型' in listed and 'fake-' not in listed and main['id'] in listed


@pytest.mark.parametrize('flag,match',[('reviewer=x.json','不在当前启用的工作流'),('identifier','ROLE=PROFILE'),
                                       ('identifier=没有这个配置','找不到')])
def test_bad_role_model_fails_before_run(tmp_path,monkeypatch,flag,match,capsys):
    from sinus_vlm import profiles
    monkeypatch.setattr(profiles,'DEFAULT_PROFILES_ROOT',tmp_path/'profiles')
    (tmp_path/'x.json').write_text('{}')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli,'run',lambda *a,**k:pytest.fail('must not run'))
    with pytest.raises(SystemExit):
        cli.main(['--ct','ct.nii','--out',str(tmp_path/'out'),'--provider','openai','--api-key','fake-k',
                  '--role-model',flag,'--allow-upload'])
    assert match in capsys.readouterr().err


def test_show_workflow_lists_model_roles(capsys):
    assert cli.main(['--show-workflow'])==0
    roles=[row['role'] for row in json.loads(capsys.readouterr().out)['model_roles']]
    assert roles==['identifier','lobe_review','boundary','coordinator','anatomy_review']
