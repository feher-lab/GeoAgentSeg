"""Per-agent model selection: one resolver, every role, no key leakage."""
import json
from types import SimpleNamespace

import pytest

from sinus_vlm import jobs, vlm, worker
from sinus_vlm.config import APIConfig
from sinus_vlm.model_plan import (ANATOMY_REVIEW, IDENTIFIER, LOBE_REVIEW, describe_plan, normalize_overrides,
                                  resolve_models, roles_for)
from sinus_vlm.pipeline import run
from sinus_vlm.workflow import AgentSpec, WorkflowSpec, default_workflow
from test_api import config_file
from test_pipeline import phantom
from test_workflow_integration import fake_transport


def api_file(tmp_path, name, key, model, **extra):
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(dict(api_key=key, base_url='https://example.invalid/v1', model=model, **extra)),
                    encoding='utf-8')
    return path


def test_roles_cover_identifier_every_enabled_refiner_and_reviewer():
    workflow = WorkflowSpec((AgentSpec('boundary', 'boundary'), AgentSpec('off', 'custom', enabled=False),
                             AgentSpec('coordinator', 'coordinator')))
    assert [role.id for role in roles_for(workflow)] == [IDENTIFIER, LOBE_REVIEW, 'boundary', 'coordinator', ANATOMY_REVIEW]
    assert [role.fixed for role in roles_for(workflow)] == [True, True, False, False, True]
    assert [role.conditional for role in roles_for(workflow)] == [False, True, False, False, False]


def test_precedence_override_then_workflow_then_default(tmp_path):
    default = APIConfig('fake-default-key', 'https://example.invalid/v1', 'default-model')
    pinned = api_file(tmp_path, 'pinned', 'fake-pinned-key', 'pinned-model')
    chosen = api_file(tmp_path, 'chosen', 'fake-chosen-key', 'chosen-model')
    workflow = WorkflowSpec((AgentSpec('boundary', 'boundary', model_profile=pinned),
                             AgentSpec('coordinator', 'coordinator', model_profile=pinned)))
    models = resolve_models(workflow, default_config=default,
                            overrides={ANATOMY_REVIEW: chosen, 'coordinator': str(chosen), 'boundary': ''})
    assert models.for_role(IDENTIFIER) is default
    assert models.for_role('boundary').model == 'pinned-model'          # workflow JSON pin
    assert models.for_role('coordinator').model == 'chosen-model'       # override beats workflow pin
    assert models.for_role(ANATOMY_REVIEW).api_key == 'fake-chosen-key'
    assert models.sources == {IDENTIFIER: 'default', LOBE_REVIEW: 'default', 'boundary': 'workflow', 'coordinator': 'override',
                              ANATOMY_REVIEW: 'override'}
    assert set(models.secrets) == {'fake-default-key', 'fake-pinned-key', 'fake-chosen-key'}
    assert models.refinement_configs().keys() == {'boundary', 'coordinator'}
    public = json.dumps([models.summary(), models.metadata()], ensure_ascii=False)
    assert 'fake-' not in public and 'chosen-model' in public
    assert '默认' in describe_plan(models.summary()) or '/' in describe_plan(models.summary())


def test_unknown_role_and_bad_shapes_fail_before_any_run(tmp_path):
    default = APIConfig('fake-key', 'https://example.invalid/v1', 'model')
    with pytest.raises(ValueError, match='不在当前启用的工作流'):
        resolve_models(default_workflow(), default_config=default, overrides={'reviewer': api_file(tmp_path, 'x', 'k', 'm')})
    for invalid in ('identifier=foo', [('a',)], [(1, 'x.json')]):
        with pytest.raises(ValueError):
            normalize_overrides(invalid)
    with pytest.raises(ValueError, match='无法读取模型配置'):
        resolve_models(default_workflow(), default_config=default, overrides={IDENTIFIER: tmp_path / 'missing.json'})


def test_pipeline_uses_selected_model_and_key_for_identifier_and_reviewer(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(vlm, 'post_json', fake_transport(calls))
    strong = api_file(tmp_path, 'strong', 'fake-strong-key', 'strong-vision')
    reviewer = api_file(tmp_path, 'reviewer', 'fake-reviewer-key', 'reviewer-vision')
    output = tmp_path / 'out'
    report = run(phantom(tmp_path), output, allow_upload=True, config_file=config_file(tmp_path),
                 role_models={IDENTIFIER: strong, ANATOMY_REVIEW: reviewer})
    assert [(c['model'], c['key']) for c in calls] == [
        ('strong-vision', 'fake-strong-key'), ('any-vision-model', 'fake-test-key'),
        ('any-vision-model', 'fake-test-key'), ('reviewer-vision', 'fake-reviewer-key')]
    assert calls[0]['prompt'].startswith('You are assisting') and calls[3]['prompt'].startswith('MAXILLARY MASK REVIEW')
    assert [row['model'] for row in report['models']] == ['strong-vision', 'any-vision-model', 'any-vision-model',
                                                          'any-vision-model', 'reviewer-vision']
    assert report['agent_review']['reviewer']['model'] == 'reviewer-vision'
    journal = json.loads((output / 'logs' / 'run.json').read_text(encoding='utf-8'))
    assert [row['source'] for row in journal['metadata']['models']] == ['override', 'default', 'default', 'default', 'override']
    for path in output.rglob('*'):
        if path.is_file() and path.suffix in ('.json', '.jsonl', '.txt', '.html'):
            text = path.read_text(encoding='utf-8')
            assert not any(key in text for key in ('fake-strong-key', 'fake-reviewer-key', 'fake-test-key'))


def test_job_carries_role_models_and_detects_a_changed_role_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'RESULTS_ROOT', tmp_path / 'results')
    reviewer = api_file(tmp_path, 'reviewer', 'fake-reviewer-key', 'reviewer-vision')
    request = jobs.JobRequest(str(phantom(tmp_path)), config_file=str(config_file(tmp_path)), allow_upload=True,
                              role_models={ANATOMY_REVIEW: str(reviewer)})
    metadata = request.validate()
    assert metadata['model'] == 'any-vision-model' and metadata['roles'][-1]['model'] == 'reviewer-vision'
    captured = {}

    def popen(args, **kwargs):
        captured['args'] = args
        return SimpleNamespace(pid=4242)
    monkeypatch.setattr(jobs.subprocess, 'Popen', popen)
    directory = jobs.launch_job(request)
    assert not any('fake-' in str(arg) for arg in captured['args'])
    payload = json.loads((directory / 'request.json').read_text(encoding='utf-8'))
    assert payload['role_models'] == {ANATOMY_REVIEW: str(reviewer.resolve())}
    assert 'fake-reviewer-key' not in (directory / 'request.json').read_text(encoding='utf-8')
    assert 'fake-reviewer-key' not in (directory / 'job.json').read_text(encoding='utf-8')
    # Editing the reviewer's profile after submission must stop before any paid call.
    reviewer.write_text(json.dumps(dict(api_key='fake-other-key', base_url='https://example.invalid/v1',
                                        model='reviewer-vision')), encoding='utf-8')
    monkeypatch.setattr('sinus_vlm.pipeline.run', lambda *a, **k: pytest.fail('must not run after change'))
    state = worker.execute_job(directory)
    assert state['status'] == 'failed' and '已改变' in state['message']
    assert 'fake-other-key' not in json.dumps(state, ensure_ascii=False)


def test_role_models_are_rejected_outside_commercial_mode(tmp_path):
    request = jobs.JobRequest(str(phantom(tmp_path)), mode='prepare',
                              role_models={IDENTIFIER: str(config_file(tmp_path))})
    with pytest.raises(ValueError, match='仅商业 API'):
        request.validate()
