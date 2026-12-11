"""Ablation switches change only this process and never let no_vlm call a model; the comparison is paired."""
import numpy as np
import pytest

from sinus_vlm import ablation, api_clients, engine, lobe_review, ostium_agents, sinus_agents, vlm
from sinus_vlm.domain import CaseSelection


@pytest.fixture
def restore(monkeypatch):
    """Register every attribute a switch may replace, so the test leaves the modules unchanged."""
    for module, name in ((engine, 'select_candidates'), (engine, '_second_look'), (engine, 'REFINEMENT_POLICY'),
                         (engine, 'prepare_case'), (lobe_review, 'prune_lobes'), (ostium_agents, 'gate_ostia'),
                         (ostium_agents, 'arbitrate'), (ostium_agents.BoundaryCriticAgent, 'run'),
                         (sinus_agents, 'review_maxillary_mask'), (vlm, 'post_json'), (api_clients, 'post_json')):
        monkeypatch.setattr(module, name, getattr(module, name))


def test_every_variant_is_described_and_full_repeat_changes_nothing(restore):
    assert set(ablation.VARIANTS) == set(ablation.SWITCHES) and ablation.ORDER[0] == 'full_repeat'
    before = (engine.select_candidates, ostium_agents.gate_ostia, engine.REFINEMENT_POLICY)
    assert ablation.apply('full_repeat') == []
    assert (engine.select_candidates, ostium_agents.gate_ostia, engine.REFINEMENT_POLICY) == before
    with pytest.raises(ValueError):
        ablation.apply('nonsense')


def test_no_vlm_switches_every_role_off_and_blocks_the_network(restore):
    ablation.apply('no_vlm')
    assert engine.REFINEMENT_POLICY == 'never'
    assert engine.select_candidates(object(), None).selections == []
    with pytest.raises(RuntimeError, match='no_vlm'):
        vlm.post_json('https://example.invalid', {})
    with pytest.raises(RuntimeError, match='no_vlm'):
        api_clients.post_json('https://example.invalid', {})


def test_switches_pass_no_model_to_the_tools(restore, monkeypatch):
    seen = []
    monkeypatch.setattr(ostium_agents, 'gate_ostia', lambda case, selection, mask, config=None: seen.append(config) or (mask, {}))
    monkeypatch.setattr(lobe_review, 'prune_lobes', lambda case, selection, mask, config=None: seen.append(config) or (mask, {}))
    ablation.apply('no_ostium_agents'); ablation.apply('no_lobe_agent')
    ostium_agents.gate_ostia(None, None, 'm', config='a model'); lobe_review.prune_lobes(None, None, 'm', 'a model')
    assert seen == [None, None]


def test_critic_off_applies_the_locator_proposal(restore):
    ablation.apply('ostium_no_critic')
    assert ostium_agents.BoundaryCriticAgent().run(None, {}, [], {}, None, None) == ({}, None, None)
    answer = dict(cut='D', confidence=0.9, structure='ostium_infundibulum')
    index, rule = ostium_agents.arbitrate(answer, None, None)
    assert index == ostium_agents.locator_index(answer) and rule == 'ablation_locator_only'


def test_review_off_passes_the_mask_on_unchanged(restore):
    ablation.apply('no_final_review')
    selection = CaseSelection([dict(side='left', candidate_id=2), dict(side='right', candidate_id=5)], dict(x=1))
    mask = np.zeros((3, 3, 3), np.uint8); mask[0] = 1; mask[2] = 2
    kept, out, audit = sinus_agents.review_maxillary_mask(None, selection, mask, None)
    assert kept.selections == selection.selections and np.array_equal(out, mask) and out is not mask
    assert audit['flagged_sides'] == [] and audit['accepted_sides'] == ['left', 'right']


def test_bootstrap_resamples_cases_and_brackets_the_mean():
    mean, low, high = ablation.bootstrap_ci({f'P{i}': [0.01 * (i % 5) - 0.02, 0.0] for i in range(40)}, n=2000)
    assert low <= mean <= high and abs(mean - (-0.0)) < 0.01
    assert ablation.bootstrap_ci({}) == (None, None, None)


def test_compare_is_paired_against_full_repeat(tmp_path, monkeypatch):
    import test_benchmark as tb
    cases = [f'P{i:03d}' for i in range(1, 9)]
    tb.fake_evaluation(tmp_path / 'main', cases, .94)
    tb.fake_evaluation(tmp_path / 'abl' / 'full_repeat' / 'openai-gpt-6.1-sol', cases, .94)
    tb.fake_evaluation(tmp_path / 'abl' / 'no_vlm' / 'openai-gpt-6.1-sol', cases, .91, fail_case='P003')
    monkeypatch.setattr(ablation, 'MAIN_RUN', tmp_path / 'main')
    rows = ablation.compare(tmp_path / 'abl', leakage=False, progress=lambda *_: None)
    by = {r['variant']: r for r in rows}
    assert set(by) == {'full (main run)', 'full_repeat', 'no_vlm'}
    assert by['full_repeat']['delta_vs_reference'] == 0.0
    assert by['no_vlm']['delta_vs_reference'] < 0 and by['no_vlm']['ci_low'] <= by['no_vlm']['ci_high']
    assert by['no_vlm']['failed_cases'] == 1           # the failed case is reported, not silently dropped
    table = (tmp_path / 'abl' / 'comparison' / 'ablation_table.md').read_text(encoding='utf-8')
    assert 'Reference: **full_repeat**' in table and '| no_vlm |' in table
    assert (tmp_path / 'abl' / 'comparison' / 'benchmark_report.md').exists()


def test_nasal_leakage_reads_nrrd_labels_like_the_scoring(tmp_path):
    import nibabel as nib
    from sinus_vlm import ct_io
    labels = np.zeros((6, 6, 6), np.uint8); labels[1:3, 1:3, 1:3] = 3; labels[4, 4, 4] = 1
    pred = np.zeros((6, 6, 6), np.uint8); pred[2, 2, 2] = 1; pred[4, 4, 4] = 2; pred[2, 1, 1] = 2
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    label_path = tmp_path / 'P001_seg.nrrd'
    header = ('NRRD0004\ntype: uint8\ndimension: 3\nspace: left-posterior-superior\nsizes: 6 6 6\n'
              'space directions: (2,0,0) (0,2,0) (0,0,2)\nkinds: domain domain domain\nendian: little\n'
              'encoding: raw\nspace origin: (0,0,0)\n\n')
    label_path.write_bytes(header.encode() + labels.transpose(2, 1, 0).tobytes())   # NRRD: x fastest
    run = tmp_path / 'm' / 'P001' / 'run'; run.mkdir(parents=True)
    image = ct_io.load_image(label_path)
    nib.save(nib.Nifti1Image(pred, image.affine), str(run / 'maxillary_mask.nii.gz'))
    loaded = np.rint(np.asanyarray(image.dataobj)).astype(int)
    expected = np.count_nonzero((pred > 0) & np.isin(loaded, (3, 4))) * 8 / 1000
    leak = ablation.nasal_leakage(tmp_path / 'm', {'P001': label_path}, {})
    assert leak == {'P001': pytest.approx(expected)} and expected > 0


def test_compare_writes_leakage_by_stage(tmp_path, monkeypatch):
    import nibabel as nib
    import test_benchmark as tb
    from sinus_vlm import evaluation
    cases = ['P001', 'P002']
    labels = {}
    for case in cases:
        ref = np.zeros((5, 5, 5), np.uint8); ref[0:2] = 3
        labels[case] = tmp_path / 'labels' / f'{case}.nii.gz'; labels[case].parent.mkdir(exist_ok=True)
        nib.save(nib.Nifti1Image(ref, np.eye(4)), str(labels[case]))
    def masks(folder, leak_final):
        for case in cases:
            run = folder / case / 'run'
            for file, leak in (('agent_refinement/ostium_gate/ungated_mask.nii.gz', 4),
                               ('agent_refinement/ostium_gate/gated_mask.nii.gz', 2), ('maxillary_mask.nii.gz', leak_final)):
                pred = np.zeros((5, 5, 5), np.uint8); pred[4] = 1; pred[1, :leak, 0] = 1
                (run / file).parent.mkdir(parents=True, exist_ok=True)
                nib.save(nib.Nifti1Image(pred, np.eye(4)), str(run / file))
    for name, leak in (('full_repeat', 1), ('no_final_review', 2)):
        folder = tmp_path / 'abl' / name / 'openai-gpt-6.1-sol'
        tb.fake_evaluation(folder, cases, .94); masks(folder, leak)
    monkeypatch.setattr(ablation, 'MAIN_RUN', tmp_path / 'none')
    monkeypatch.setattr(evaluation, 'find_cases', lambda dataset, dedupe=True: [dict(case=c, label=labels[c]) for c in cases])
    rows = ablation.compare(tmp_path / 'abl', progress=lambda *_: None)
    assert {r['variant']: r['nasal_leak_ml_total'] for r in rows} == {'full_repeat': 0.0, 'no_final_review': 0.0}
    table = (tmp_path / 'abl' / 'comparison' / 'ablation_table.md').read_text(encoding='utf-8')
    assert '| full_repeat | 0.0 | 0.0 | 0.0 |' in table          # 1 mm^3 voxels: 4 / 2 / 1 uL, rounded
    per_case = (tmp_path / 'abl' / 'comparison' / 'ablation_leakage_per_case.csv').read_text(encoding='utf-8-sig')
    assert 'full_repeat,P001,0.004,0.002,0.001' in per_case and 'no_final_review,P002,0.004,0.002,0.002' in per_case
