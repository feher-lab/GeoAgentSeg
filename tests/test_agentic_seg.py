"""Generic layer (agentic_seg): specs, operators, controller and the built-in tasks on phantoms.

No network and no patient data: models are stubs or a fake transport.
"""
import json
from dataclasses import replace

import nibabel as nib
import numpy as np
import pytest

from agentic_seg import get_task, list_tasks, run_task
from agentic_seg import operators
from agentic_seg.decision import SelectionDecision, decide
from agentic_seg.phantoms import abdomen_phantom, chest_phantom, head_phantom, save_phantom
from agentic_seg.priors import body_frame
from agentic_seg.scan import load_scan
from agentic_seg.spec import Prior, Target, TaskSpec, Trim, Window, task_from_dict
from agentic_seg.tasks.maxillary_sinus import SPEC as SINUS
from agentic_seg.tasks.nasopharynx import CT as PHARYNX


@pytest.fixture(scope='module')
def phantoms(tmp_path_factory):
    root = tmp_path_factory.mktemp('phantoms')
    return dict(
        head=save_phantom(root, 'head', *head_phantom()),
        head_unscaled=save_phantom(root, 'head_unscaled', *head_phantom(scale=(1.2, 1400.0), pharynx_label=7)),
        chest=save_phantom(root, 'chest', *chest_phantom()),
        abdomen=save_phantom(root, 'abdomen', *abdomen_phantom()))


def dice_of(report):
    return {name: row['dice'] for name, row in report['metrics'].items()}


# ---- spec -------------------------------------------------------------------------------

def test_every_builtin_spec_survives_a_json_round_trip():
    for task in list_tasks():
        again = task_from_dict(json.loads(json.dumps(task.spec.to_dict())))
        assert again.to_dict() == task.spec.to_dict()


def test_spec_rejects_unknown_fields_and_features():
    data = PHARYNX.to_dict()
    with pytest.raises(ValueError, match='unknown field'):
        task_from_dict(dict(data, threshold=-300))
    with pytest.raises(ValueError, match='Unknown prior feature'):
        Prior(gates={'depth': (0, 1)})
    with pytest.raises(ValueError, match='mirror_of'):
        TaskSpec(name='x', title='x', material='air', targets=(
            Target('a', 1, 'a', prior=Prior(mirror_of='b')),))
    with pytest.raises(ValueError, match='unique'):
        TaskSpec(name='x', title='x', material='air', targets=(Target('a', 1, 'a'), Target('b', 1, 'b')))


def test_window_polarity_follows_the_intensity_range():
    assert Window(-1200, -300).polarity == 'dark'
    assert Window(250, 4000).polarity == 'bright'


def test_a_task_json_file_can_be_run_by_path(tmp_path, phantoms):
    path = tmp_path / 'my_task.json'
    path.write_text(json.dumps(dict(PHARYNX.to_dict(), name='my_pharynx')), encoding='utf-8')
    report = run_task(str(path), phantoms['head'][0], tmp_path / 'out', reference=phantoms['head'][1])
    assert report['task'] == 'my_pharynx' and report['metrics']['pharynx']['dice'] > 0.9


# ---- built-in tasks on phantoms ----------------------------------------------------------

def test_sinus_spec_selects_each_side_and_matches_the_sinus_pipeline_stage(tmp_path, phantoms):
    image, label = phantoms['head']
    report = run_task('maxillary_sinus_generic', image, tmp_path / 'out', reference=label)
    assert min(dice_of(report).values()) > 0.97
    # Same voxels as sinus_vlm: propose -> position prior -> segment.
    from sinus_vlm import core
    from sinus_vlm.completion import complete_selection
    volume = core.load_volume(image)
    components, candidates = core.propose(volume)
    selections, _ = complete_selection(volume, candidates, [])
    legacy = core.native_array(volume, core.segment(volume, components, candidates, selections))
    mine = np.asanyarray(nib.load(str(tmp_path / 'out' / 'mask.nii.gz')).dataobj)
    assert np.array_equal(mine, legacy)


def test_pharynx_is_found_and_thin_passages_are_trimmed(tmp_path, phantoms):
    image, label = phantoms['head']
    report = run_task('nasopharynx', image, tmp_path / 'trim', reference=label)
    untrimmed = run_task(replace(PHARYNX, targets=(replace(PHARYNX.targets[0], trim=None),)), image,
                         tmp_path / 'plain', reference=label)
    assert report['metrics']['pharynx']['dice'] > 0.93
    assert report['targets']['pharynx']['volume_ml'] < untrimmed['targets']['pharynx']['volume_ml']
    assert [d['step'] for d in report['decisions']] == ['select', 'trim_pharynx']


def test_cbct_spec_calibrates_a_scan_without_hounsfield_units(tmp_path, phantoms):
    image, label = phantoms['head_unscaled']
    report = run_task('pharyngeal_airway_cbct', image, tmp_path / 'cbct', reference=label)
    assert report['calibration']['applied'] is True
    assert report['metrics']['pharynx']['dice'] > 0.93
    # The uncalibrated CT spec finds no air in the same file.
    plain = run_task('nasopharynx', image, tmp_path / 'ct', reference=label, labels='pharynx=7')
    assert plain['targets']['pharynx']['volume_ml'] == 0 and plain['warnings']


def test_chest_lungs_and_trachea(tmp_path, phantoms):
    image, label = phantoms['chest']
    scores = dice_of(run_task('chest_lungs_trachea', image, tmp_path / 'out', reference=label))
    assert scores['left_lung'] > 0.97 and scores['right_lung'] > 0.97 and scores['trachea'] > 0.8


def test_dense_target_ignores_spine_and_out_of_place_calcifications(tmp_path, phantoms):
    image, label = phantoms['abdomen']
    report = run_task('urinary_stones', image, tmp_path / 'out', reference=label)
    assert min(dice_of(report).values()) > 0.9
    assert len(report['targets']['right_stones']['selected_options']) == 2
    truth = np.asanyarray(nib.load(str(label)).dataobj)
    mask = np.asanyarray(nib.load(str(tmp_path / 'out' / 'mask.nii.gz')).dataobj)
    # Spine, vascular calcification and pelvic phlebolith are options or filtered bodies, never mask.
    assert ((mask > 0) & (truth == 0)).sum() <= 0.2 * (truth > 0).sum()
    candidates = json.loads((tmp_path / 'out' / 'candidates.json').read_text(encoding='utf-8'))['candidates']
    assert len(candidates) == 5                                   # 3 stones + 2 distractors; the spine is too large


def test_oracle_is_never_below_the_default(tmp_path, phantoms):
    image, label = phantoms['head']
    default = run_task('nasopharynx', image, tmp_path / 'd', reference=label)
    oracle = run_task('nasopharynx', image, tmp_path / 'o', mode='oracle', reference=label)
    assert oracle['metrics']['pharynx']['dice'] >= default['metrics']['pharynx']['dice']
    assert {d['source'] for d in oracle['decisions']} == {'oracle'}


# ---- operators ---------------------------------------------------------------------------

def test_trim_options_are_nested_bounded_and_only_remove():
    mask = np.zeros((60, 60, 40), dtype=bool)
    mask[20:40, 20:40, 10:30] = True            # lumen
    mask[29:31, 40:58, 19:21] = True            # thin channel
    trim = Trim(radii_mm=(1.5, 3.0, 20.0), default_index=0, max_remove_fraction=0.5)
    sl, options = operators.thin_trim_options(mask, np.ones(3), trim)
    assert len(options) == 2                    # the 20 mm opening would remove everything: not offered
    previous = mask[sl]
    for option in options:
        assert not np.any(option['mask'] & ~previous) and option['removed_fraction'] <= 0.5
        previous = option['mask']
    full = np.zeros_like(mask); full[sl] = options[0]['mask']
    assert not full[29:31, 45:58, 19:21].any() and full[25:35, 25:35, 15:25].all()


def test_body_envelope_keeps_enclosed_air_and_drops_room_air():
    data = np.full((60, 60, 4), -1000.0, dtype=np.float32)
    data[10:50, 10:50] = 40
    data[25:35, 25:35] = -1000                  # enclosed cavity
    envelope = operators.body_envelope(data, np.ones(3))
    assert envelope[30, 30, 0] and not envelope[2, 2, 0]


# ---- controller --------------------------------------------------------------------------

@pytest.fixture(scope='module')
def sinus_case(phantoms):
    scan = load_scan(phantoms['head'][0])
    components, candidates, grid = operators.enumerate_options(scan, SINUS)
    decision = SelectionDecision(SINUS, candidates, body_frame(scan))
    return decision, decision.default()


def stub(answer):
    calls = []

    def model(prompt, images, schema):
        calls.append(prompt)
        return (answer if isinstance(answer, str) else json.dumps(answer)), dict(usage=dict(total_tokens=1))
    model.calls = calls
    return model


def answer(**targets):
    return dict(selections=[dict(target=name, candidate_ids=ids, confidence=0.9, reason='r') for name, ids in targets.items()])


def test_valid_model_answer_is_used(sinus_case):
    decision, default = sinus_case
    choice, record = decide(decision, 'vlm', stub(answer(**default)))
    assert choice == default and record.source == 'model' and record.model['answers']


def test_unknown_id_or_broken_json_falls_back_to_the_default(sinus_case):
    decision, default = sinus_case
    for bad in (answer(left=[9999], right=default['right']), 'not json at all', dict(selections='x'),
                answer(left=default['left'], right=default['left'])):
        choice, record = decide(decision, 'vlm', stub(bad))
        assert choice == default and record.source == 'default_after_unusable_answer' and record.notes


def test_wrong_side_is_replaced_and_a_missing_target_is_filled(sinus_case):
    decision, default = sinus_case
    swapped = answer(left=default['right'], right=default['left'])
    choice, record = decide(decision, 'vlm', stub(swapped))
    assert choice == default and record.source == 'model_completed_by_controller'
    assert any('outside the position limits' in note for note in record.notes)
    choice, record = decide(decision, 'vlm', stub(answer(left=default['left'])))
    assert choice == default and any('filled by the position prior' in note for note in record.notes)


def test_low_confidence_gets_one_second_look_only_when_other_views_exist(sinus_case):
    decision, default = sinus_case
    unsure = dict(selections=[dict(target=n, candidate_ids=i, confidence=0.3) for n, i in default.items()])
    model = stub(unsure)
    decide(decision, 'vlm', model)
    assert len(model.calls) == 1
    with_views = SelectionDecision(decision.spec, decision.candidates, decision.frame, supplementary=['x.png'])
    model = stub(unsure)
    _, record = decide(with_views, 'vlm', model)
    assert len(model.calls) == 2 and 'SECOND LOOK' in model.calls[1] and len(record.model['answers']) == 2


def test_infrastructure_errors_are_not_hidden_by_a_default(sinus_case):
    decision, _ = sinus_case

    def broken(prompt, images, schema):
        raise ConnectionError('network down')
    with pytest.raises(ConnectionError):
        decide(decision, 'vlm', broken)


def test_prompt_is_built_from_the_spec_only(sinus_case):
    decision, _ = sinus_case
    prompt, images, schema = decision.request()
    assert 'maxillary sinus' in prompt and 'ethmoid cells' in prompt and 'CORONAL' in prompt
    assert schema['properties']['selections']['items']['properties']['target']['enum'] == ['left', 'right']
    chest_prompt, _, _ = SelectionDecision(get_task('chest_lungs_trachea').spec, decision.candidates,
                                           decision.frame).request()
    assert 'maxillary' not in chest_prompt and 'trachea' in chest_prompt


# ---- run_task guards and the real adapter path ---------------------------------------------

def test_vlm_mode_needs_consent_and_oracle_needs_a_reference(tmp_path, phantoms):
    image, _ = phantoms['head']
    with pytest.raises(ValueError, match='allow_upload'):
        run_task('nasopharynx', image, tmp_path / 'a', mode='vlm', model=stub({}))
    with pytest.raises(ValueError, match='reference'):
        run_task('nasopharynx', image, tmp_path / 'b', mode='oracle')


def test_vlm_run_through_the_project_adapter_with_a_fake_transport(tmp_path, phantoms, monkeypatch):
    from sinus_vlm import vlm
    image, label = phantoms['head']
    config = tmp_path / 'model.json'
    config.write_text(json.dumps(dict(api_key='sk-test-SECRET-123', base_url='https://example.invalid/v1',
                                      model='fake-vision', json_mode=False)), encoding='utf-8')
    seen = []

    def transport(url, body, key=None, timeout=180, **kwargs):
        text = body['messages'][0]['content'][0]['text']
        seen.append((url, len(body['messages'][0]['content']) - 1))
        if 'BOUNDARY AGENT' in text:
            reply = dict(choice='B', confidence=0.8, reason='passages end here')
        else:
            reply = dict(selections=[dict(target='pharynx', candidate_ids=[json.loads(text.rsplit('\n', 1)[1])[2]['id']],
                                          confidence=0.9, reason='midline posterior tube')])
        return dict(id='resp-1', model='fake-vision', usage=dict(prompt_tokens=10, completion_tokens=5),
                    choices=[dict(message=dict(content='Here is my answer:\n```json\n' + json.dumps(reply) + '\n```'),
                                  finish_reason='stop')])
    monkeypatch.setattr(vlm, 'post_json', transport)
    out = tmp_path / 'run'
    report = run_task('nasopharynx', image, out, mode='vlm', model_config=config, allow_upload=True, reference=label)
    assert [d['source'] for d in report['decisions']] == ['model', 'model']
    assert report['decisions'][1]['choice'] == 'B' and report['model'] == 'fake-vision'
    assert len(seen) == 2 and all(images >= 1 for _, images in seen)        # images were attached
    assert (out / 'logs' / 'run.json').is_file()
    logged = ''.join(p.read_text(encoding='utf-8', errors='ignore') for p in out.rglob('*') if p.suffix in ('.json', '.jsonl'))
    assert 'sk-test-SECRET-123' not in logged


def test_sinus_instance_calls_the_existing_pipeline_unchanged(tmp_path, monkeypatch):
    from sinus_vlm import pipeline
    calls = []
    monkeypatch.setattr(pipeline, 'run', lambda *args, **kwargs: calls.append((args, kwargs)) or dict(status='unreviewed'))
    report = run_task('maxillary_sinus', 'scan.nii.gz', tmp_path, mode='vlm', model_config='models/m.json', allow_upload=True)
    assert report == dict(status='unreviewed')
    assert calls == [(('scan.nii.gz', tmp_path), dict(mode='vlm', allow_upload=True, config_file='models/m.json',
                                                      intensity_offset=0.0))]
    with pytest.raises(ValueError, match='maxillary_sinus_generic'):
        run_task('maxillary_sinus', 'scan.nii.gz', tmp_path, mode='default')


def test_evaluate_writes_a_summary_and_resumes(tmp_path, phantoms):
    from agentic_seg.evaluate import evaluate
    dataset = phantoms['chest'][0].parent.parent
    summary = evaluate('chest_lungs_trachea', dataset, tmp_path / 'ev', cases=['chest'], progress=lambda *_: None)
    assert summary['default']['left_lung']['dice_mean'] > 0.97 and summary['oracle']['trachea']['n'] == 1
    assert (tmp_path / 'ev' / 'per_case.csv').is_file() and 'left_lung' in (tmp_path / 'ev' / 'summary.md').read_text(encoding='utf-8')
    again = evaluate('chest_lungs_trachea', dataset, tmp_path / 'ev', cases=['chest'], progress=lambda *_: None)
    assert again == summary


# ---- instances with their own tools: anchors, residual region, blobs, plane options ----------

@pytest.fixture(scope='module')
def head_with_cells(tmp_path_factory):
    return save_phantom(tmp_path_factory.mktemp('cells'), 'head_cells', *head_phantom(cells=True))


def test_blobs_are_the_bulbous_parts_and_leave_thin_passages_alone():
    region = np.zeros((70, 70, 40), dtype=bool)
    region[10:30, 10:30, 10:30] = True          # cell
    region[19:21, 30:65, 19:21] = True          # passage, 2 voxels wide

    class Scan:
        spacing = np.ones(3); affine = np.eye(4); voxel_ml = 0.001
        data = np.zeros(region.shape, dtype=np.float32)
    components, candidates = operators.blobs(region, Scan, radius_mm=3.0, shell_mm=1.5, min_ml=0.01)
    assert len(candidates) == 1 and components[20, 20, 20] == candidates[0]['id']
    assert not components[19:21, 40:65, 19:21].any()


def test_partition_landmark_finds_where_a_midline_wall_ends():
    from agentic_seg import landmarks
    region = np.zeros((60, 80, 30), dtype=bool)
    region[10:50, 5:30, 5:25] = True            # one cavity crossing the midline
    region[10:28, 30:75, 5:25] = True           # two passages ...
    region[32:50, 30:75, 5:25] = True           # ... with a 4-voxel wall between them
    profile = landmarks.partition_height(region, 30, np.ones(3))
    assert profile[20] == 0 and profile[50] == 20
    assert landmarks.run_end(profile, 60, -1, threshold=10) == 30
    assert landmarks.run_end(profile, 20, -1, threshold=10) is None
    assert landmarks.plane_options(30, (-4, 0, 4), 2.0, 80) == [28, 30, 32]


def test_anchor_frame_measures_positions_relative_to_the_anchors(phantoms):
    from agentic_seg.priors import anchor_frame, candidate_features
    scan = load_scan(phantoms['head'][0])
    truth = np.asanyarray(nib.load(str(phantoms['head'][1])).dataobj)
    frame = anchor_frame(scan, {'left': truth == 2, 'right': truth == 1})
    assert abs(frame.midline_x_mm) < 0.6
    roof = dict(center_ras_mm=[0.0, 18.0, frame.z_hi], volume_ml=1.0)
    below = dict(center_ras_mm=[0.0, 18.0, frame.z_lo - 10.0], volume_ml=1.0)
    assert candidate_features(roof, frame)['si'] == pytest.approx(1.0)
    assert candidate_features(below, frame)['si'] < 0
    assert anchor_frame(scan, {'left': truth == 99}, fallback='body') == 'body'


def test_nasal_airway_is_built_from_anchors_blobs_and_a_plane(tmp_path, head_with_cells):
    image, label = head_with_cells
    report = run_task('nasal_airway', image, tmp_path / 'out', reference=label)
    assert min(dice_of(report).values()) > 0.95
    steps = {d['step']: d for d in report['decisions']}
    assert list(steps) == ['maxillary_sinus_generic/select', 'other_cavities', 'choana_plane', 'upper_width']
    assert len(steps['other_cavities']['choice']['cells_above']) == 2          # the two cells above the roofs
    assert steps['choana_plane']['options'] == list('ABCDE') and steps['upper_width']['default'] == 'keep'
    # Basins are the wrong options for the same structure: the ceiling of "nasal_cavity" stays far below.
    ceiling = run_task('nasal_cavity', image, tmp_path / 'basins', mode='oracle', reference=label)
    assert max(dice_of(ceiling).values()) < min(dice_of(report).values())


def test_a_model_moves_the_plane_and_an_option_that_was_not_offered_is_refused(tmp_path, head_with_cells):
    image, label = head_with_cells
    asked = []

    def model(prompt, images, schema):
        header = prompt.split('\n', 1)[0]
        asked.append(header)
        if header.endswith('BOUNDARY AGENT'):
            plane = 'coronal plane' in prompt
            return json.dumps(dict(choice='E' if plane else 'keep')), {}
        if header.startswith('NASAL_AIRWAY_OTHER_CAVITIES'):
            return json.dumps(dict(selections=[])), {}                 # the model excludes nothing
        table = json.loads(prompt.rsplit('\n', 1)[1])
        lateral = sorted(table, key=lambda c: -c['volume_ml'])[:2]
        return json.dumps(dict(selections=[dict(target='left' if c['x_mm'] < 0 else 'right', candidate_ids=[c['id']],
                                                confidence=0.9) for c in lateral])), {}
    report = run_task('nasal_airway', image, tmp_path / 'vlm', mode='vlm', model=model, allow_upload=True, reference=label)
    steps = {d['step']: d for d in report['decisions']}
    assert steps['choana_plane']['choice'] == 'E' and steps['choana_plane']['source'] == 'model'
    assert steps['other_cavities']['choice'] == {} and steps['other_cavities']['source'] == 'model'
    assert len(asked) == 4 and len(report['decisions']) == 4

    def keeps_plane(prompt, images, schema):                            # 'keep' is not a plane option
        return (json.dumps(dict(choice='keep')), {}) if 'BOUNDARY AGENT' in prompt else model(prompt, images, schema)
    report = run_task('nasal_airway', image, tmp_path / 'vlm2', mode='vlm', model=keeps_plane, allow_upload=True)
    steps = {d['step']: d for d in report['decisions']}
    assert steps['choana_plane']['choice'] == 'C' and steps['choana_plane']['source'] == 'default_after_unusable_answer'
    assert steps['upper_width']['source'] == 'model'


# ---- datasets ------------------------------------------------------------------------------

def test_nnunet_layout_resolves_labels_by_name_from_dataset_json(tmp_path, phantoms):
    import shutil
    from agentic_seg.datasets import open_dataset
    root = tmp_path / 'Dataset112_ToothFairy3'
    (root / 'imagesTr').mkdir(parents=True); (root / 'labelsTr').mkdir()
    shutil.copy(phantoms['head_unscaled'][0], root / 'imagesTr' / 'case1_0000.nii.gz')
    shutil.copy(phantoms['head_unscaled'][1], root / 'labelsTr' / 'case1.nii.gz')
    (root / 'dataset.json').write_text(json.dumps(dict(labels={
        'background': 0, 'Right Maxillary Sinus': 1, 'Left Maxillary Sinus': 2, 'Pharynx': 7})), encoding='utf-8')
    spec, cases = open_dataset(root)
    assert spec.name == 'toothfairy' and [c['case'] for c in cases] == ['case1']
    report = run_task('pharyngeal_airway_cbct', cases[0]['image'], tmp_path / 'a', reference=cases[0]['reference'])
    assert report['metrics']['pharynx']['dice'] > 0.93
    sinus = run_task('maxillary_sinus_generic', cases[0]['image'], tmp_path / 'b', reference=cases[0]['reference'])
    assert set(sinus['metrics']) == {'left', 'right'}
    # nnU-Net v1 writes value -> name; a name that is missing is reported with the names that exist.
    (root / 'dataset.json').write_text(json.dumps(dict(labels={'0': 'background', '7': 'Throat'})), encoding='utf-8')
    _, cases = open_dataset(root)
    with pytest.raises(ValueError, match="'Pharynx' is not in dataset.json.*throat"):
        run_task('pharyngeal_airway_cbct', cases[0]['image'], tmp_path / 'c', reference=cases[0]['reference'])


def test_case_folder_layout_unites_one_mask_file_per_structure(tmp_path, phantoms):
    import shutil
    from agentic_seg.datasets import open_dataset
    from agentic_seg.evaluate import evaluate
    root = tmp_path / 'Totalsegmentator_dataset_v201'
    case = root / 's0001'; (case / 'segmentations').mkdir(parents=True)
    shutil.copy(phantoms['chest'][0], case / 'ct.nii.gz')
    truth = nib.load(str(phantoms['chest'][1]))
    data = np.asanyarray(truth.dataobj)
    upper = np.arange(data.shape[2])[None, None, :] >= data.shape[2] // 2
    parts = {'lung_upper_lobe_left': (data == 1) & upper, 'lung_lower_lobe_left': (data == 1) & ~upper,
             'lung_upper_lobe_right': (data == 2) & upper, 'lung_middle_lobe_right': np.zeros(data.shape, bool),
             'lung_lower_lobe_right': (data == 2) & ~upper, 'trachea': data == 3}
    for name, mask in parts.items():
        image = nib.Nifti1Image(mask.astype(np.uint8), truth.affine); image.header.set_xyzt_units('mm')
        nib.save(image, str(case / 'segmentations' / f'{name}.nii.gz'))
    spec, cases = open_dataset(root)
    assert spec.name == 'totalsegmentator' and len(cases) == 1
    summary = evaluate('chest_lungs_trachea', root, tmp_path / 'ev', modes=('default',), progress=lambda *_: None)
    assert summary['default']['left_lung']['dice_mean'] > 0.97 and summary['default']['trachea']['dice_mean'] > 0.8


def test_a_dataset_description_overrides_the_tasks_fallback_label(tmp_path, phantoms):
    import shutil
    from agentic_seg.datasets import open_dataset
    root = tmp_path / 'NasalSeg'
    (root / 'images').mkdir(parents=True); (root / 'labels').mkdir()
    shutil.copy(phantoms['head'][0], root / 'images' / 'P1_img.nii.gz')
    shutil.copy(phantoms['head'][1], root / 'labels' / 'P1_seg.nii.gz')
    spec, cases = open_dataset(root)
    assert spec.name == 'nasalseg'
    scan = load_scan(cases[0]['image'])
    assert set(cases[0]['reference'].masks(scan, get_task('nasal_airway').spec)) == {'left_cavity', 'right_cavity', 'pharynx'}
    # NasalSeg has no lungs: the chest task's fallback values 1, 2, 3 must not be read as lungs here.
    assert cases[0]['reference'].masks(scan, get_task('chest_lungs_trachea').spec) == {}
    with pytest.raises(ValueError, match='Unknown dataset'):
        open_dataset(root, kind='nope')


# --- controls for "does the model's choice help?" -------------------------------------------

def test_random_mode_is_reproducible_and_checked_by_the_controller(tmp_path, phantoms):
    image, label = phantoms['head']
    first = run_task('nasopharynx', image, tmp_path / 'a', mode='random', reference=label, seed=3)
    again = run_task('nasopharynx', image, tmp_path / 'b', mode='random', reference=label, seed=3)
    assert [d['choice'] for d in first['decisions']] == [d['choice'] for d in again['decisions']]
    assert all(d['source'].startswith('random') for d in first['decisions'])
    assert first['seed'] == 3 and 'metrics' in first


def test_blind_mode_sends_no_image_and_says_so(tmp_path, phantoms):
    image, _ = phantoms['head']
    seen = []

    def model(prompt, images, schema):
        seen.append((prompt, list(images)))
        return json.dumps(dict(selections=[])), dict(usage=None)
    with pytest.raises(ValueError, match='allow_upload'):
        run_task('nasopharynx', image, tmp_path / 'a', mode='vlm_blind', model=model)
    run_task('nasopharynx', image, tmp_path / 'b', mode='vlm_blind', model=model, allow_upload=True)
    assert seen and all(images == [] for _, images in seen)
    assert all('NO IMAGES ARE ATTACHED' in prompt for prompt, _ in seen)


def test_checkpoint_pairs_and_selection_efficiency():
    from agentic_seg.evaluate import checkpoint
    rows = []
    for case, (rnd, dft, vlm, blind, orc) in dict(c1=(0.2, 0.6, 0.8, 0.5, 0.9), c2=(0.4, 0.7, 0.7, 0.6, 0.9)).items():
        for mode, value in dict(default=dft, vlm=vlm, vlm_blind=blind, oracle=orc).items():
            rows.append(dict(case=case, mode=mode, target='t', status='ok', dice=value))
        rows += [dict(case=case, mode='random', target='t', status='ok', dice=rnd + d) for d in (-0.1, 0.1)]
    result = checkpoint(rows)
    pairs = {(p['a'], p['b']): p for p in result['pairs']}
    assert pairs[('vlm', 'default')]['mean'] == pytest.approx(0.1)
    assert pairs[('vlm', 'vlm_blind')]['better'] == 2
    eff = result['efficiency']['t']
    assert eff['room'] == pytest.approx(0.6)
    assert eff['vlm'] == pytest.approx((0.75 - 0.3) / 0.6, abs=1e-3)
