"""LLM-readable report: every metric in one Markdown + JSON file, refreshed on interaction."""
import json

from sinus_vlm import conversation, physician_memory as memory, vlm
from sinus_vlm.llm_report import METRICS_NAME, REPORT_NAME, collect, write_llm_report
from test_conversation import cfg, coronal
from test_doctor_iterations import result


def test_report_has_fixed_sections_and_machine_readable_block(tmp_path):
    directory, ct = result(tmp_path)
    path = write_llm_report(directory, 'dr_test')
    text = path.read_text(encoding='utf-8')
    for heading in ('## 1. Summary', '## 4. Candidates and identification', '## 8. Volumes and 3D meshes',
                    '## 9. Accuracy against ground truth', '## 10. Physician conversation and revisions',
                    '## Appendix: machine-readable metrics'):
        assert heading in text
    block = json.loads(text.split('```json\n', 1)[1].split('\n```', 1)[0])
    assert block['conventions']['labels'] == {'1': 'patient left', '2': 'patient right'}
    assert json.loads((path.parent / METRICS_NAME).read_text(encoding='utf-8'))['report_version'] == 1


def test_report_follows_conversation_and_confirmed_revision(tmp_path, monkeypatch):
    directory, ct = result(tmp_path); path = cfg(tmp_path)
    monkeypatch.setattr(memory, 'MEMORY_ROOT', tmp_path / 'memory')
    monkeypatch.setattr(vlm, '_request_model', lambda *a, **k: (json.dumps(coronal()), {}))
    turn = conversation.submit_instruction(directory, ct, 'dr_test', '左侧收紧 fake-conversation-key', path,
                                           allow_upload=True, current_coronal_index=10)
    report = directory / REPORT_NAME
    assert 'awaiting_confirmation' in report.read_text(encoding='utf-8')
    conversation.confirm_turn(directory, ct, 'dr_test', turn['turn_id'], confirmed=True)
    data = collect(directory, 'dr_test')
    assert data['physician']['current_revision_id'].startswith('rev_')
    assert data['physician']['volumes_ml']['left'] > 0
    assert data['physician']['turns'][-1]['proposal']['plane'] == 'coronal'
    text = report.read_text(encoding='utf-8')
    assert '[committed]' in text and 'fake-conversation-key' not in text
