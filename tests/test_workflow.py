"""Declarative workflows never import code or bypass the final anatomy gate."""
import json
from pathlib import Path
import pytest
from sinus_vlm import workflow as w


def write(tmp_path, rows, **changes):
    value=dict(version=1,refinement_agents=rows);value.update(changes)
    path=tmp_path/'workflow.json';path.write_text(json.dumps(value),encoding='utf-8')
    return path


def defaults():
    return [dict(id='boundary',kind='boundary'),dict(id='coordinator',kind='coordinator')]


def test_defaults_keep_four_commercial_roles():
    spec=w.load_workflow()
    assert [a.id for a in spec.enabled_agents]==['boundary','coordinator']
    assert spec.expected_api_calls==4
    assert spec.as_dict()['fixed_constraints']['final_anatomy_review_required']


def test_prompt_snapshot_relative_paths_and_custom_full_sequence(tmp_path):
    prompt=tmp_path/'task.txt';prompt.write_text('Inspect the medial wall.',encoding='utf-8')
    rows=defaults();rows.insert(1,dict(id='medial',kind='custom',prompt_file='task.txt',
        evidence='coordinator',model_profile='profile.json'))
    spec=w.load_workflow(write(tmp_path,rows))
    agent=spec.enabled_agents[1]
    assert agent.prompt_file==prompt and agent.model_profile==tmp_path/'profile.json'
    assert agent.evidence_kind=='coordinator' and spec.expected_api_calls==5
    prompt.write_text('Changed after load.',encoding='utf-8')
    assert agent.read_prompt()=='Inspect the medial wall.'
    assert agent.prompt_sha256 and 'api_key' not in json.dumps(spec.as_dict())


@pytest.mark.parametrize('rows',[
    [],[dict(id='b',kind='boundary')],
    [dict(id='b',kind='boundary'),dict(id='b',kind='coordinator')],
    [dict(id='b',kind='coordinator'),dict(id='c',kind='boundary')],
    [dict(id='b',kind='boundary'),dict(id='c',kind='boundary')],
    [dict(id='b',kind='boundary'),dict(id='c',kind='coordinator'),dict(id='d',kind='coordinator')],
    [dict(id='b',kind='boundary',enabled=False),dict(id='c',kind='coordinator')],
    [dict(id='b',kind='boundary',enabled='false'),dict(id='c',kind='coordinator')],
    [dict(id='../escape',kind='boundary'),dict(id='c',kind='coordinator')],
    [dict(id='con',kind='boundary'),dict(id='c',kind='coordinator')],
    [dict(id='com1',kind='boundary'),dict(id='c',kind='coordinator')],
    [dict(id='b',kind='python:evil'),dict(id='c',kind='coordinator')],
    [dict(id='b',kind='boundary',shell_mm=20),dict(id='c',kind='coordinator')],
    [dict(id='b',kind='boundary'),dict(id='x',kind='custom'),dict(id='c',kind='coordinator')],
    [dict(id='b',kind='boundary',evidence='coordinator'),dict(id='c',kind='coordinator')],
])
def test_invalid_workflow_cannot_bypass_or_replace_safety(tmp_path,rows):
    with pytest.raises(ValueError):w.load_workflow(write(tmp_path,rows))


@pytest.mark.parametrize('changes',[dict(version=True),dict(version=2),dict(target='ethmoid'),dict(import_module='evil')])
def test_schema_rejects_unsupported_top_level(tmp_path,changes):
    with pytest.raises(ValueError):w.load_workflow(write(tmp_path,defaults(),**changes))


def test_disabled_specialist_is_not_executed(tmp_path):
    rows=defaults();rows.insert(1,dict(id='optional',kind='custom',enabled=False))
    assert w.load_workflow(write(tmp_path,rows)).expected_api_calls==4


def test_custom_prompt_cannot_be_url_or_missing_file(tmp_path):
    for path in ('https://example.invalid/prompt','missing.txt'):
        rows=defaults();rows.insert(1,dict(id='extra',kind='custom',prompt_file=path))
        with pytest.raises(ValueError):w.load_workflow(write(tmp_path,rows))


def test_python_registry_is_explicit_and_cannot_replace_builtin(monkeypatch):
    class Specialist:pass
    w.register_agent_kind('test_specialist',Specialist,evidence_kind='coordinator')
    try:
        assert isinstance(w.get_factory('test_specialist')(),Specialist)
        assert w.AgentSpec('focus','test_specialist').evidence_kind=='coordinator'
        with pytest.raises(ValueError):w.register_agent_kind('boundary',Specialist)
        with pytest.raises(ValueError):w.register_agent_kind('test_specialist',Specialist)
    finally:
        w._REGISTRY.pop('test_specialist')


def test_model_profile_is_resolved_only_on_explicit_request(tmp_path,monkeypatch):
    from sinus_vlm import config
    default=object();spec=w.AgentSpec('b','boundary')
    assert w.resolve_model(spec,default) is default
    sentinel=object();path=tmp_path/'profile.json'
    monkeypatch.setattr(config,'load_api_config',lambda p:sentinel if p==path else pytest.fail('unexpected path'))
    assert w.resolve_model(w.AgentSpec('b','boundary',model_profile=path),default) is sentinel
