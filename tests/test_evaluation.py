"""NRRD input, ground-truth metrics and the dataset evaluation runner (no API)."""
import gzip
import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from sinus_vlm import ct_io, jobs, vlm, worker
from sinus_vlm.evaluate import oracle_case, run_evaluation
from sinus_vlm.evaluation import (case_key, compare_masks, evaluate_mask, find_cases, guess_label_path,
                                  load_ground_truth, parse_label_spec)
from sinus_vlm.pipeline import run
from test_workflow_integration import fake_transport

SPACING = (0.6, 0.6, 1.5)


def write_nrrd(path, array, *, space='left-posterior-superior', spacing=SPACING, origin=(10.0, -20.0, 30.0),
               encoding='gzip', zflip=False):
    directions = [(spacing[0], 0, 0), (0, spacing[1], 0), (0, 0, -spacing[2] if zflip else spacing[2])]
    header = ['NRRD0005', '# synthetic', f"type: {'int16' if array.dtype == np.int16 else 'uint8'}",
              'dimension: 3', f'space: {space}', 'sizes: ' + ' '.join(map(str, array.shape)),
              'space directions: ' + ' '.join('(' + ','.join(map(str, d)) + ')' for d in directions),
              'kinds: domain domain domain', 'endian: little', f'encoding: {encoding}',
              'space origin: (' + ','.join(map(str, origin)) + ')', 'note:=free-form metadata', '']
    data = np.asfortranarray(array).tobytes(order='F')
    path.write_bytes(('\n'.join(header) + '\n').encode() + (gzip.compress(data) if encoding == 'gzip' else data))
    return path


def sinus_phantom(tmp_path, name='P001', *, gt_left_value=2, gt_right_value=1, zflip_label=False):
    """LPS volume: two air boxes; LPS +x (high index) is patient LEFT."""
    shape = (64, 64, 24)
    ct = np.full(shape, 40, np.int16)
    ct[6:22, 20:44, 4:20] = -1000    # low x index -> LPS x small -> patient RIGHT
    ct[42:58, 20:44, 4:20] = -1000   # high x index -> patient LEFT
    label = np.zeros(shape, np.int16)
    label[6:22, 20:44, 4:20] = gt_right_value
    label[42:58, 20:44, 4:20] = gt_left_value
    label[30:34, 20:30, 4:20] = 3   # another structure that must be ignored
    images, labels = tmp_path / 'images', tmp_path / 'labels'
    images.mkdir(parents=True, exist_ok=True); labels.mkdir(parents=True, exist_ok=True)
    return (write_nrrd(images / f'{name}_img.nrrd', ct),
            write_nrrd(labels / f'{name}_seg.nrrd', label, zflip=zflip_label, origin=(10.0, -20.0, 400.0) if zflip_label
                       else (10.0, -20.0, 30.0)))


def test_nrrd_reader_matches_geometry_and_raw_encoding(tmp_path):
    data = np.arange(4 * 5 * 6, dtype=np.int16).reshape((4, 5, 6))
    for encoding in ('gzip', 'raw'):
        path = write_nrrd(tmp_path / f'v_{encoding}.nrrd', data, encoding=encoding)
        array, affine, fields = ct_io.read_nrrd(path)
        assert np.array_equal(array, data) and fields['encoding'] == encoding
        assert np.allclose(affine, [[-0.6, 0, 0, -10], [0, -0.6, 0, 20], [0, 0, 1.5, 30], [0, 0, 0, 1]])
    image = ct_io.load_image(tmp_path / 'v_gzip.nrrd')
    assert image.header.get_xyzt_units()[0] == 'mm' and nib.aff2axcodes(image.affine) == ('L', 'P', 'S')
    ras = write_nrrd(tmp_path / 'ras.nrrd', data, space='right-anterior-superior')
    assert np.allclose(ct_io.read_nrrd(ras)[1][:3, 3], (10, -20, 30))


@pytest.mark.parametrize('mutate,match', [(lambda t: t.replace('dimension: 3', 'dimension: 2'), '三维'),
                                          (lambda t: t.replace('left-posterior-superior', 'scanner-xyz'), '坐标空间'),
                                          (lambda t: t.replace('type: int16', 'type: block'), '数据类型')])
def test_nrrd_reader_rejects_unsupported_headers(tmp_path, mutate, match):
    path = write_nrrd(tmp_path / 'v.nrrd', np.zeros((4, 4, 4), np.int16))
    head, _, body = path.read_bytes().partition(b'\n\n')
    path.write_bytes(mutate(head.decode()).encode() + b'\n\n' + body)
    with pytest.raises(ValueError, match=match):
        ct_io.read_nrrd(path)


def test_metrics_on_known_overlap():
    gt = np.zeros((20, 20, 20), bool); gt[5:15, 5:15, 5:15] = True
    pred = np.zeros_like(gt); pred[5:15, 5:15, 7:17] = True   # shifted 2 voxels in z
    row = compare_masks(pred, gt, np.array([1.0, 1.0, 1.0]), 0.001)
    assert row['dice'] == pytest.approx(0.8) and row['iou'] == pytest.approx(0.8 / 1.2, abs=1e-4)
    assert row['hd95_mm'] == pytest.approx(2.0) and row['status'] == 'ok'
    assert compare_masks(np.zeros_like(gt), gt, np.ones(3), 0.001)['status'] == 'missed'
    assert compare_masks(np.zeros_like(gt), np.zeros_like(gt), np.ones(3), 0.001)['dice'] is None


def test_ground_truth_sides_follow_physical_position_not_label_order(tmp_path):
    ct, label = sinus_phantom(tmp_path)
    gt = load_ground_truth(label, ct)
    assert gt.label_values == {'left': 2, 'right': 1} and gt.checks['side_rule'] == 'centroid_ras_x'
    assert gt.checks['label_geometry_matches_ct'] and gt.checks['gt_air_fraction'] == 1.0
    assert parse_label_spec('left=1,right=2') == ((1, 2), {'left': 1, 'right': 2})
    explicit = load_ground_truth(label, ct, labels='left=1,right=2')
    pred = np.zeros(explicit.masks['left'].shape, np.uint8)
    pred[explicit.masks['left']] = 1; pred[explicit.masks['right']] = 2
    assert evaluate_mask(pred, explicit)['sides']['left']['dice'] == 1.0
    swapped = evaluate_mask(np.where(pred == 1, 2, np.where(pred == 2, 1, 0)), gt)
    assert not swapped['laterality_swapped']  # correct sides by position
    assert evaluate_mask(pred, gt)['laterality_swapped']


def test_label_with_wrong_header_geometry_is_index_aligned_and_flagged(tmp_path):
    ct, label = sinus_phantom(tmp_path, zflip_label=True)
    gt = load_ground_truth(label, ct)
    assert not gt.checks['label_geometry_matches_ct'] and gt.checks['aligned']
    with pytest.raises(ValueError, match='尺寸'):
        write_nrrd(tmp_path / 'small.nrrd', np.zeros((8, 8, 8), np.int16))
        load_ground_truth(tmp_path / 'small.nrrd', ct)


def test_case_pairing_dedupe_and_label_guess(tmp_path):
    ct, label = sinus_phantom(tmp_path, 'P001')
    sinus_phantom(tmp_path, 'P002')            # voxel-identical scan
    assert case_key('P001_img.nrrd') == case_key('P001_seg.nrrd') == 'P001'
    cases = find_cases(tmp_path)
    assert [c['case'] for c in cases] == ['P001', 'P002'] and cases[1]['duplicate_of'] == 'P001'
    assert guess_label_path(ct) == label


def test_pipeline_runs_on_nrrd_and_oracle_scores_the_local_algorithm(tmp_path):
    ct, label = sinus_phantom(tmp_path)
    result = oracle_case(ct, label, tmp_path / 'oracle', opening_mm=1.0)
    assert {s['side'] for s in result['selections']} == {'left', 'right'}
    for side in ('left', 'right'):
        assert result['metrics']['sides'][side]['dice'] > 0.95
        assert result['diagnostics'][side]['gt_covered_by_candidates'] > 0.9
    mask = nib.load(str(tmp_path / 'oracle' / 'oracle_mask.nii.gz'))
    assert mask.shape == (64, 64, 24) and np.allclose(mask.affine, ct_io.load_image(ct).affine)


def test_dataset_runner_oracle_and_paid_mode_guard(tmp_path):
    sinus_phantom(tmp_path / 'data', 'P001'); sinus_phantom(tmp_path / 'data', 'P002')
    out = tmp_path / 'eval'
    summary = run_evaluation(tmp_path / 'data', out, mode='oracle', opening_mm=1.0, progress=None)
    assert summary['evaluated_cases'] == 1 and summary['duplicates_skipped'][0]['case'] == 'P002'
    stage = summary['stages']['oracle']['sides']
    assert stage['left']['dice']['mean'] > 0.95 and stage['right']['dice']['mean'] > 0.95
    assert (out / 'per_case.csv').exists() and '理想识别上限' in (out / 'summary.md').read_text(encoding='utf-8')
    with pytest.raises(ValueError, match='allow-upload'):
        run_evaluation(tmp_path / 'data', tmp_path / 'paid', mode='vlm')


def test_vlm_mode_scores_every_stage_and_identification(tmp_path, monkeypatch):
    sinus_phantom(tmp_path / 'data', 'P001')
    calls = []
    # fake_transport labels candidates with canonical x < 32 as LEFT; the LPS file is
    # flipped on load, so the high-index (patient-left) box lands there: correct sides.
    monkeypatch.setattr(vlm, 'post_json', fake_transport(calls))
    cfg = tmp_path / 'api.json'
    cfg.write_text(json.dumps(dict(api_key='fake-eval-key', base_url='https://example.invalid/v1', model='m')))
    summary = run_evaluation(tmp_path / 'data', tmp_path / 'eval', mode='vlm', opening_mm=1.0, config_file=cfg,
                             allow_upload=True, progress=None)
    assert len(calls) == 4 and summary['expected_api_calls'] == 4
    assert {'oracle', 'coarse', 'boundary', 'coordinated', 'final'} <= set(summary['stages'])
    assert summary['identification']['left'] == dict(n=1, correct=1, abstained=0)
    assert summary['stages']['final']['sides']['left']['dice']['mean'] > 0.9
    assert 'fake-eval-key' not in (tmp_path / 'eval' / 'summary.json').read_text(encoding='utf-8')
    calls.clear()
    again = run_evaluation(tmp_path / 'data', tmp_path / 'eval', mode='existing', opening_mm=1.0, progress=None)
    assert not calls and again['stages']['final'] == summary['stages']['final']
    assert again['identification'] == summary['identification']


def test_gui_job_with_ground_truth_writes_evaluation(tmp_path, monkeypatch):
    ct, label = sinus_phantom(tmp_path)
    monkeypatch.setattr(jobs, 'RESULTS_ROOT', tmp_path / 'results')
    monkeypatch.setattr(vlm, 'post_json', fake_transport([]))
    cfg = tmp_path / 'api.json'
    cfg.write_text(json.dumps(dict(api_key='fake-gt-key', base_url='https://example.invalid/v1', model='m')))
    monkeypatch.setattr(jobs.subprocess, 'Popen',
                        lambda args, **kw: (worker.execute_job(args[-1]), SimpleNamespace(pid=1))[1])
    request = jobs.JobRequest(str(ct), config_file=str(cfg), allow_upload=True, opening_mm=1.0,
                              ground_truth_file=str(label))
    directory = jobs.launch_job(request)
    state = jobs.read_job(directory)
    assert state['evaluation'] == 'evaluation.json', state
    data = json.loads((directory / 'evaluation.json').read_text(encoding='utf-8'))
    assert set(data['stages']) >= {'coarse', 'final'}
    with pytest.raises(ValueError, match='无法计算精度'):
        jobs.JobRequest(str(ct), mode='prepare', ground_truth_file=str(label)).validate()


