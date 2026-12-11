import pytest
import csv
import json

import nibabel as nib
import numpy as np

from sinus_vlm import benchmark
from sinus_vlm.baselines import local_vlm, nnunet
from sinus_vlm.local_interface import api_file_status


def _volume(shape=(40, 30, 20)):
    ct = np.full(shape, -1000, np.int16)
    ct[4:36, 3:27, 2:18] = 40                      # head, centred at x = 20
    gt = np.zeros(shape, np.uint8)
    ct[8:14, 10:18, 6:12] = -1000; gt[8:14, 10:18, 6:12] = 1        # smaller x
    ct[26:32, 10:18, 6:12] = -1000; gt[26:32, 10:18, 6:12] = 2
    return ct, gt


def _dataset(tmp_path, names=('P001', 'P002')):
    root = tmp_path / 'data'
    (root / 'images').mkdir(parents=True); (root / 'labels').mkdir()
    affine = np.diag([2.0, 2.0, 2.0, 1.0])      # 2 mm voxels: each side > 1 mL
    for index, name in enumerate(names):
        ct, gt = _volume()
        ct[0, 0, index] = -999                     # not voxel-identical
        for array, path in ((ct, root / 'images' / f'{name}.nii.gz'), (gt, root / 'labels' / f'{name}.nii.gz')):
            image = nib.Nifti1Image(array, affine); image.header.set_xyzt_units('mm'); nib.save(image, str(path))
    return root


def test_split_sides_uses_head_midline():
    ct, gt = _volume()
    mask, mid = nnunet.split_sides(gt > 0, ct, np.eye(4))
    assert abs(mid - 19.5) < 2
    assert set(np.unique(mask[gt == 1])) == {1} and set(np.unique(mask[gt == 2])) == {2}
    empty, none = nnunet.split_sides(np.zeros_like(gt), ct, np.eye(4))
    assert not empty.any() and none is None


def test_prepare_writes_nnunet_layout(tmp_path):
    data = _dataset(tmp_path)
    cases = nnunet.prepare(data, tmp_path / 'work', progress=lambda *_: None)
    target = tmp_path / 'work' / 'nnUNet_raw' / nnunet.DATASET_NAME
    assert cases == ['P001', 'P002']
    meta = json.loads((target / 'dataset.json').read_text())
    assert meta['labels'] == {'background': 0, 'maxillary_sinus': 1} and meta['numTraining'] == 2
    label = nib.load(str(target / 'labelsTr' / 'P001.nii.gz'))
    assert set(np.unique(np.asanyarray(label.dataobj))) == {0, 1}
    assert np.allclose(label.affine, nib.load(str(target / 'imagesTr' / 'P001_0000.nii.gz')).affine)


def test_score_uses_cross_validation_predictions_and_merges(tmp_path):
    data = _dataset(tmp_path)
    work = tmp_path / 'work'
    for fold, case in ((0, 'P001'), (1, 'P002')):
        folder = nnunet.fold_dir(work, 'nnUNetTrainer', fold) / 'validation'
        folder.mkdir(parents=True)
        _, gt = _volume()
        nib.save(nib.Nifti1Image((gt > 0).astype(np.uint8), np.diag([2.0, 2.0, 2.0, 1.0])), str(folder / f'{case}.nii.gz'))
    out = tmp_path / 'nnunet_cv'
    nnunet.score(data, work, out, progress=lambda *_: None)
    rows = [r for r in csv.DictReader((out / 'per_case.csv').open(encoding='utf-8-sig')) if r['stage'] == 'final']
    assert {r['case'] for r in rows} == {'P001', 'P002'}
    assert all(float(r['dice']) == 1.0 for r in rows if r['side'] in ('left', 'right'))
    assert json.loads((out / 'P002' / 'run' / 'status.json').read_text())['fold'] == 'fold_1'
    report = tmp_path / 'merged'
    results = benchmark.merge([out, tmp_path / 'missing'], report, progress=lambda *_: None, min_cases=1)
    assert results[0]['model'].startswith('nnU-Net') and results[0]['final']['dice']['mean'] == 1.0
    assert 'Merged report' in (report / 'benchmark_report.md').read_text(encoding='utf-8')


def test_local_vlm_setup_requires_vision(tmp_path, monkeypatch):
    calls = []

    def fake(path, body=None, *, server=None, timeout=None):
        calls.append((path, body))
        if path == '/api/version':
            return {'version': '0.30.0'}
        if path == '/api/tags':
            return {'models': [{'name': 'qwen3-vl:8b'}, {'name': 'textonly:7b'}]}
        if path == '/api/show':
            return {'capabilities': ['completion', 'vision'] if 'vl' in body['model'] else ['completion']}
        return {'status': 'success'}

    monkeypatch.setattr(local_vlm, '_call', fake)
    ready, refused = local_vlm.setup([('qwen3-vl:8b', 10, 6, 'Qwen3-VL'), ('textonly:7b', 6, 4, 'x')], tmp_path,
                                     progress=lambda *_: None, test=False)
    assert [r['tag'] for r in ready] == ['qwen3-vl:8b'] and refused[0][0] == 'textonly:7b'
    create = next(body for path, body in calls if path == '/api/create')
    assert create['from'] == 'qwen3-vl:8b' and create['parameters']['num_ctx'] == local_vlm.CONTEXT
    status = api_file_status(ready[0]['config'], strict=True, check_key=True)
    assert status['ready'] and status['model'] == 'qwen3-vl-8b-sinus'


def test_choose_by_gpu_memory():
    small = local_vlm.choose(local_vlm.MODELS, 12)
    assert small and all(m[1] <= 12 for m in small) and 'qwen3.5:35b' not in {m[0] for m in small}
    tags = [m[0] for m in local_vlm.MODELS]
    assert len(tags) == len(set(tags)) >= 25 and set(local_vlm.CORE) <= set(tags)
    assert len({local_vlm.local_name(t) for t in tags}) == len(tags)
    assert all(len(m) == 4 and m[2] < m[1] for m in local_vlm.MODELS)
    assert len(local_vlm.choose(local_vlm.MODELS, None)) == len(local_vlm.MODELS)


def test_fewshot_splits_are_nested_and_share_the_test_cases(tmp_path, monkeypatch):
    folder = nnunet.paths(tmp_path)['preprocessed'] / nnunet.DATASET_NAME
    folder.mkdir(parents=True)
    train = [f'P{i:03d}' for i in range(104)]
    base = [dict(train=train, val=['T1', 'T2'])] + [dict(train=['x'], val=['y'])] * 4
    (folder / 'splits_final.json').write_text(json.dumps(base))
    folds, full = nnunet.fewshot_splits(tmp_path)
    assert full == 104 and folds == {5: 5, 10: 6, 20: 7, 52: 8}
    splits = json.loads((folder / 'splits_final.json').read_text())
    assert len(splits) == 9 and splits[:5] == base
    assert set(splits[5]['train']) < set(splits[6]['train']) < set(splits[8]['train']) < set(train)
    assert all(s['val'] == ['T1', 'T2'] for s in splits[5:])
    assert nnunet.fewshot_splits(tmp_path)[0] == folds and json.loads((folder / 'splits_final.json').read_text()) == splits
    calls = []
    monkeypatch.setattr(nnunet, 'train', lambda work, venv, trainer, folds, progress: calls.append(('train', trainer, folds)))
    monkeypatch.setattr(nnunet, 'score', lambda dataset, work, out, **kw: calls.append(('score', out.name, kw['folds'])))
    nnunet.fewshot('ds', tmp_path, 'venv', tmp_path / 'out', trainer='nnUNetTrainer_100epochs', progress=lambda *_: None)
    assert calls[0] == ('train', 'nnUNetTrainer_250epochs', (0,)) and calls[1] == ('train', 'nnUNetTrainer_100epochs', (5, 6, 7, 8))
    assert [c[1] for c in calls[2:]] == ['n104', 'n005', 'n010', 'n020', 'n052']


def test_early_stop_rule_uses_only_the_training_loss(monkeypatch):
    import importlib.util, sys, types
    for name in ('nnunetv2', 'nnunetv2.training', 'nnunetv2.training.nnUNetTrainer'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    import inspect

    class Base:
        def __init__(self, plans, configuration, fold, dataset_json, device='cuda'):
            self.my_init_kwargs = {}
            for k in inspect.signature(self.__init__).parameters.keys():     # what nnU-Net does
                self.my_init_kwargs[k] = locals()[k]
            self.num_epochs = 1000
    fake = types.ModuleType('nnunetv2.training.nnUNetTrainer.nnUNetTrainer')
    fake.nnUNetTrainer = Base
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    torch = types.ModuleType('torch'); torch.device = lambda name: name
    monkeypatch.setitem(sys.modules, 'torch', torch)
    spec = importlib.util.spec_from_file_location('es', nnunet.Path(nnunet.__file__).with_name('nnunet_earlystop_trainer.py'))
    es = importlib.util.module_from_spec(spec); spec.loader.exec_module(es)
    falling = [-0.5 - 0.01 * i for i in range(80)]
    assert es.should_stop(falling, min_epochs=50, patience=20, min_delta=0.002)[0] is False
    flat = [-0.5 - 0.01 * i for i in range(40)] + [-0.9] * 60
    stop, gain = es.should_stop(flat, min_epochs=50, patience=20, min_delta=0.002)
    assert stop and gain < 0.002
    assert es.should_stop(flat[:30], min_epochs=50, patience=20, min_delta=0.002) == (False, None)
    trainer = es.nnUNetTrainer_SinusEarlyStop(plans={}, configuration='3d_fullres', fold=5, dataset_json={}, device='cuda')
    assert trainer.num_epochs == 250 and set(trainer.my_init_kwargs) == {'plans', 'configuration', 'fold', 'dataset_json', 'device'}
    trainer.logger = types.SimpleNamespace(get_value=lambda key, step: [1.0, 0.5])
    assert trainer._training_losses() == [1.0, 0.5]


def _source_function(path, name, extra=''):
    """Load one function (and constants) from a file whose imports need torch/nnunetv2."""
    import ast
    tree = ast.parse(nnunet.Path(path).read_text(encoding='utf-8'))
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == name)
            or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets))]
    namespace = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def test_generic_training_uses_the_same_early_stop_rule_as_nnunet():
    here = nnunet.Path(nnunet.__file__)
    generic = _source_function(here.with_name('generic_nets_train.py'), 'should_stop')
    trainer = _source_function(here.with_name('nnunet_earlystop_trainer.py'), 'should_stop')
    cls = [v for v in trainer.values() if isinstance(v, type)]
    assert not cls
    sequences = [[-0.5 - 0.01 * i for i in range(80)], [-0.5 - 0.01 * i for i in range(40)] + [-0.9] * 60,
                 [1.0 - 0.003 * i for i in range(120)], [0.4] * 30]
    for losses in sequences:
        a = generic['should_stop'](losses, min_epochs=50, patience=20, min_delta=0.002)
        b = trainer['should_stop'](losses, min_epochs=50, patience=20, min_delta=0.002)
        assert a == b
    assert (generic['MIN_EPOCHS'], generic['PATIENCE'], generic['MIN_DELTA'], generic['MAX_EPOCHS']) == (50, 20, 0.002, 250)


def test_generic_models_are_consistent_and_accept_their_patch():
    from sinus_vlm.baselines import generic_nets
    models = _source_function(nnunet.Path(nnunet.__file__).with_name('generic_nets_train.py'), '_none_')['MODELS']
    assert set(models) == set(generic_nets.DISPLAY) and all(models[k][0] == generic_nets.DISPLAY[k] for k in models)
    swin = models['swinunetr'][3]
    assert all(v % 32 == 0 for v in swin)


def _fake_nnunet_files(tmp_path, train, test):
    pre = nnunet.paths(tmp_path)['preprocessed'] / nnunet.DATASET_NAME
    raw = nnunet.paths(tmp_path)['raw'] / nnunet.DATASET_NAME
    pre.mkdir(parents=True); (raw / 'imagesTr').mkdir(parents=True); (raw / 'labelsTr').mkdir(parents=True)
    (pre / 'splits_final.json').write_text(json.dumps([dict(train=train, val=test)] * 5))
    (pre / 'nnUNetPlans.json').write_text(json.dumps(dict(transpose_forward=[0, 1, 2], configurations={'3d_fullres': dict(
        spacing=[1.5, 0.5859375, 0.5859375], patch_size=[56, 192, 160])})))
    (pre / 'dataset_fingerprint.json').write_text(json.dumps(dict(foreground_intensity_properties_per_channel={'0': dict(
        percentile_00_5=-1024.0, percentile_99_5=0.0, mean=-929.39, std=191.64)})))
    return raw


def test_generic_config_is_read_from_the_nnunet_files(tmp_path):
    from sinus_vlm.baselines import generic_nets
    raw = _fake_nnunet_files(tmp_path, ['P001', 'P002'], ['P003'])
    for c in ('P001', 'P002', 'P003'):
        (raw / 'imagesTr' / f'{c}_0000.nii.gz').write_bytes(b'x'); (raw / 'labelsTr' / f'{c}.nii.gz').write_bytes(b'x')
    config = generic_nets.build_config(tmp_path, tmp_path / 'cfg.json')
    assert config['train'] == ['P001', 'P002'] and config['test'] == ['P003']
    assert config['spacing_xyz'] == [0.5859375, 0.5859375, 1.5] and config['patch_xyz'] == [160, 192, 64]
    assert config['clip'] == [-1024.0, 0.0] and config['mean'] == -929.39 and config['std'] == 191.64
    assert json.loads((tmp_path / 'cfg.json').read_text())['images']['P003'].endswith('P003_0000.nii.gz')
    (raw / 'labelsTr' / 'P003.nii.gz').unlink()
    import pytest
    with pytest.raises(ValueError, match='P003'):
        generic_nets.build_config(tmp_path, tmp_path / 'cfg.json')


def test_generic_run_trains_each_model_scores_it_and_survives_a_failure(tmp_path, monkeypatch):
    from sinus_vlm.baselines import generic_nets
    data = _dataset(tmp_path, names=('P001', 'P002', 'P003'))
    raw = _fake_nnunet_files(tmp_path / 'work', ['P001', 'P002'], ['P003'])
    for c in ('P001', 'P002', 'P003'):
        (raw / 'imagesTr' / f'{c}_0000.nii.gz').write_bytes(b'x'); (raw / 'labelsTr' / f'{c}.nii.gz').write_bytes(b'x')
    calls = []

    def fake_run(command, env, progress):
        model, folder = command[command.index('--model') + 1], nnunet.Path(command[command.index('--out') + 1])
        calls.append((model, '--smoke' in command))
        if model == 'unetr':
            raise RuntimeError('python stopped with exit code 3')
        if '--smoke' not in command:
            (folder / 'predictions').mkdir(parents=True, exist_ok=True)
            _, gt = _volume()
            nib.save(nib.Nifti1Image((gt > 0).astype(np.uint8), np.diag([2.0, 2.0, 2.0, 1.0])),
                     str(folder / 'predictions' / 'P003.nii.gz'))
            (folder / 'training.json').write_text(json.dumps(dict(epochs=96)))
    monkeypatch.setattr(generic_nets, 'ensure_monai', lambda venv, progress: 'torch 2.9 monai 1.6.1')
    monkeypatch.setattr(generic_nets, 'venv_python', lambda venv: 'python')
    monkeypatch.setattr(generic_nets, '_run', fake_run)
    import pytest
    with pytest.raises(RuntimeError, match='unetr'):
        generic_nets.run(data, tmp_path / 'work', 'venv', tmp_path / 'out', models=('unet', 'unetr', 'segresnet'),
                         progress=lambda *_: None)
    assert calls == [('unet', True), ('unet', False), ('unetr', True), ('segresnet', True), ('segresnet', False)]
    method = json.loads((tmp_path / 'out' / 'unet' / 'method.json').read_text())
    assert method['method'] == '3D U-Net (MONAI)' and method['training']['epochs'] == 96
    rows = [r for r in csv.DictReader((tmp_path / 'out' / 'segresnet' / 'per_case.csv').open(encoding='utf-8-sig'))
            if r['stage'] == 'final' and r['side'] in ('left', 'right')]
    assert [float(r['dice']) for r in rows] == [1.0, 1.0]
    calls.clear()
    with pytest.raises(RuntimeError):
        generic_nets.run(data, tmp_path / 'work', 'venv', tmp_path / 'out', models=('unet', 'unetr'),
                         progress=lambda *_: None)
    assert calls == [('unetr', True)]                      # finished models are not trained again


def test_merge_leaves_out_methods_with_too_few_finished_cases(tmp_path):
    from sinus_vlm import benchmark
    import test_benchmark as tb
    cases = [f'P{i:03d}' for i in range(1, 23)]
    tb.fake_evaluation(tmp_path / 'full' / 'a', cases, .9)
    tb.fake_evaluation(tmp_path / 'full' / 'quota', cases[:2], .95)
    results = benchmark.merge([tmp_path / 'full'], tmp_path / 'out', progress=lambda *_: None)
    assert [r['model'] for r in results] == ['a']
    report = (tmp_path / 'out' / 'benchmark_report.md').read_text(encoding='utf-8')
    assert 'Left out (too few finished cases):** quota (2)' in report


def test_generic_training_does_not_share_random_transforms_between_threads():
    text = nnunet.Path(nnunet.__file__).with_name('generic_nets_train.py').read_text(encoding='utf-8')
    assert 'use_thread_workers=True' not in text      # MONAI: random transforms are not thread-safe
    assert 'num_workers=0, buffer_size' in text
    assert 'data_version=DATA_VERSION' in text


def test_local_models_go_into_the_chosen_folder(tmp_path, monkeypatch):
    store = tmp_path / 'E' / 'ollama_models'
    assert local_vlm.manifest_path(store, 'qwen3-vl:8b') == store / 'manifests/registry.ollama.ai/library/qwen3-vl/8b'
    assert local_vlm.manifest_path(store, 'qwen3-vl-8b-sinus:latest').parts[-3:] == ('library', 'qwen3-vl-8b-sinus', 'latest')
    assert local_vlm.manifest_path(store, 'hf.co/org/model:q4').parts[-4:] == ('hf.co', 'org', 'model', 'q4')
    newer = store / 'manifests-v2' / 'ollama.com' / 'library' / 'gemma4-31b-sinus' / 'latest'   # Ollama 0.40 layout
    newer.parent.mkdir(parents=True); newer.write_text('{}')
    assert local_vlm.stored_in(store, 'gemma4-31b-sinus:latest') and not local_vlm.stored_in(store, 'gemma4:31b')
    newer.unlink()
    have = set()

    def fake(path, body=None, *, server=None, timeout=None):
        if path == '/api/tags':
            return {'models': [{'name': n} for n in sorted(have)]}
        if path == '/api/show':
            return {'capabilities': ['completion', 'vision']}
        return {'status': 'success'}

    def pull_into(folder):
        def pull(tag, server=None, progress=None):
            local_vlm.manifest_path(folder, tag).parent.mkdir(parents=True, exist_ok=True)
            local_vlm.manifest_path(folder, tag).write_text('{}')
            have.add(tag)
        return pull

    monkeypatch.setattr(local_vlm, '_call', fake)
    monkeypatch.setattr(local_vlm, 'ensure_server', lambda server, progress, models_dir: '0.30')
    monkeypatch.setattr(local_vlm, 'free_gb', lambda folder: 100)
    monkeypatch.setattr(local_vlm, 'pull', pull_into(store))
    model = ('qwen3-vl:8b', 9, 6, 'Qwen3-VL')
    ready, refused = local_vlm.setup([model], tmp_path / 'cfg', progress=lambda *_: None, models_dir=store, test=False)
    assert [r['tag'] for r in ready] == ['qwen3-vl:8b'] and not refused
    # a server that downloads somewhere else is caught after the first download
    have.clear()
    monkeypatch.setattr(local_vlm, 'pull', pull_into(tmp_path / 'C'))
    with pytest.raises(local_vlm.WrongFolder, match='not into'):
        local_vlm.setup([('gemma4:e4b', 11, 10, 'Gemma 4'), model], tmp_path / 'cfg', progress=lambda *_: None,
                        models_dir=store, test=False)
    assert 'qwen3-vl:8b' not in have          # nothing more was downloaded after that
    # a server that already lists models from another folder is refused before any download
    with pytest.raises(local_vlm.OllamaError, match='not using that folder'):
        local_vlm.setup([model], tmp_path / 'cfg', progress=lambda *_: None, models_dir=store, test=False)
    # not enough space for a large model: it is skipped, a smaller one is still downloaded
    have.clear()
    monkeypatch.setattr(local_vlm, 'pull', pull_into(store))
    monkeypatch.setattr(local_vlm, 'free_gb', lambda folder: 12)
    ready, refused = local_vlm.setup([('gemma4:31b', 24, 20, 'Gemma 4'), model], tmp_path / 'cfg',
                                     progress=lambda *_: None, models_dir=store, test=False)
    assert [r['tag'] for r in ready] == ['qwen3-vl:8b'] and 'not enough space' in refused[0][1]
    assert 'gemma4:31b' not in have


def test_local_thinking_is_switched_off_and_each_model_must_pass_a_test_call(tmp_path, monkeypatch):
    sent = []

    def fake(path, body=None, *, server=None, timeout=None):
        if path == '/api/tags':
            return {'models': [{'name': 'qwen3.5:9b'}, {'name': 'medgemma:4b'}, {'name': 'broken:1b'}]}
        if path == '/api/show':
            return {'capabilities': ['completion', 'vision'] + (['thinking'] if 'qwen' in body['model'] else [])}
        if path == '/v1/chat/completions':
            sent.append(body)
            if body['model'].startswith('broken'):
                return {'choices': [{'message': {'content': '', 'reasoning': 'x' * 500}, 'finish_reason': 'length'}]}
            return {'choices': [{'message': {'content': '{"images": 4, "ok": true}'}, 'finish_reason': 'stop'}]}
        return {'status': 'success'}

    monkeypatch.setattr(local_vlm, '_call', fake)
    monkeypatch.setattr(local_vlm, 'ensure_server', lambda server, progress, models_dir: '0.40')
    monkeypatch.setattr(local_vlm, 'test_png', lambda side=1344, seed=0: 'AAAA')
    models = [('qwen3.5:9b', 10, 7, 'Qwen3.5'), ('medgemma:4b', 6, 3.3, 'MedGemma'), ('broken:1b', 2, 1, 'x')]
    ready, refused = local_vlm.setup(models, tmp_path, progress=lambda *_: None)
    assert [r['tag'] for r in ready] == ['qwen3.5:9b', 'medgemma:4b']
    assert refused[0][0] == 'broken:1b' and 'empty answer' in refused[0][1] and 'length' in refused[0][1]
    qwen = json.loads((tmp_path / 'qwen3.5-9b-sinus.json').read_text())
    medgemma = json.loads((tmp_path / 'medgemma-4b-sinus.json').read_text())
    assert qwen['extra_body'] == {'reasoning_effort': 'none'} and 'extra_body' not in medgemma
    assert sent[0]['reasoning_effort'] == 'none' and 'reasoning_effort' not in sent[1]
    assert sum(1 for c in sent[0]['messages'][0]['content'] if c['type'] == 'image_url') == 4
    status = api_file_status(str(tmp_path / 'qwen3.5-9b-sinus.json'), strict=True, check_key=True)
    assert status['ready']
    # download only: no test call (it would use the GPU)
    sent.clear()
    local_vlm.setup(models[:1], tmp_path, progress=lambda *_: None, test=False)
    assert not sent


def test_results_of_an_older_local_protocol_are_moved_aside(tmp_path):
    old = tmp_path / 'full_local_vlm'
    (old / 'qwen3.5-9b-sinus').mkdir(parents=True)
    (old / 'benchmark_plan.json').write_text('{}')
    out = local_vlm.prepare_out(old, progress=lambda *_: None)
    assert out == old and not (out / 'benchmark_plan.json').exists()
    assert (tmp_path / 'full_local_vlm_old_protocol_v1' / 'benchmark_plan.json').exists()
    (out / 'benchmark_plan.json').write_text('{}')
    local_vlm.prepare_out(out, progress=lambda *_: None)          # same protocol: kept, resumes
    assert (out / 'benchmark_plan.json').exists()
