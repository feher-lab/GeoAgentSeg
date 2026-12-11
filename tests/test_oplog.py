"""Operation records: detailed, readable, and free of secrets."""
import json

from sinus_vlm import oplog


def test_record_is_written_as_json_and_as_readable_text_without_secrets():
    oplog.log('segmentation_started', user='dr_a', ct='P004_img.nrrd', api_key='sk-SECRET', prompt='long prompt',
              nested=dict(password='x', threshold=-300), usage=dict(input_tokens=10, output_tokens=5), note='n' * 900)
    rows = [json.loads(line) for path in oplog.ROOT.glob('*.jsonl') for line in path.read_text(encoding='utf-8').splitlines()]
    row = rows[-1]
    assert row['user'] == 'dr_a' and row['action'] == 'segmentation_started' and row['ct'] == 'P004_img.nrrd'
    assert 'api_key' not in row and 'prompt' not in row and row['nested'] == {'threshold': -300}
    assert row['usage'] == {'input_tokens': 10, 'output_tokens': 5} and len(row['note']) <= oplog.MAX_TEXT + 3
    text = next(oplog.ROOT.glob('*.log')).read_text(encoding='utf-8')
    assert 'segmentation_started' in text and 'dr_a' in text and 'sk-SECRET' not in text


def test_writing_never_raises(monkeypatch, tmp_path):
    blocker = tmp_path / 'file'; blocker.write_text('x')
    monkeypatch.setattr(oplog, 'ROOT', blocker / 'cannot')
    assert oplog.log('anything')['action'] == 'anything'


def test_pipeline_stages_model_calls_and_results_are_recorded(tmp_path, monkeypatch):
    from sinus_vlm.audit import RunAudit
    audit = RunAudit(tmp_path / 'job' / 'result', secrets=['sk-SECRET'])
    call = audit.api_call(dict(agent_role='ostium_locator', provider='openai', model='m1', prompt='sk-SECRET'))
    call.completed(usage=dict(input_tokens=3, output_tokens=2))
    rows = [json.loads(line) for path in oplog.ROOT.glob('*.jsonl') for line in path.read_text(encoding='utf-8').splitlines()]
    row = next(r for r in rows if r['action'] == 'model_call')
    assert row['agent_role'] == 'ostium_locator' and row['model'] == 'm1' and row['status'] == 'completed'
    assert row['usage']['input_tokens'] == 3 and 'sk-SECRET' not in json.dumps(rows)
