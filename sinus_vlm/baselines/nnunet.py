"""nnU-Net v2 baseline: 5-fold cross-validation on the same dataset, scored like the agent.

    python -m sinus_vlm.baselines.nnunet all --dataset NasalSeg

Steps (each can be run alone; every step resumes where it stopped):

    prepare   NasalSeg -> nnU-Net raw format (Dataset501_MaxillarySinus)
    plan      nnUNetv2_plan_and_preprocess (3d_fullres)
    train     nnUNetv2_train, folds 0-4; a finished fold is skipped, an interrupted one continues
    score     each case is scored with the prediction of the fold that did NOT train on it
              (nnU-Net's own validation output), with the same metrics as the agent

Design choices (write them in the methods section):
- One foreground label, "maxillary sinus air space" (left + right). nnU-Net mirrors images
  left-right during augmentation, which makes separate left/right labels unreliable. The
  side of every predicted voxel is assigned afterwards by the head midline (soft-tissue
  extent), the same rule the agent's anatomical prior uses. No other post-processing.
- Voxel-identical duplicate scans are left out (the same as in the agent benchmark), so a
  scan cannot be in a training and a validation fold at the same time.
- nnU-Net runs in its own environment (``.venv-nnunet``, PyTorch + nnunetv2) so that the
  workstation's environment is not changed. This module only calls its programs.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from ..evaluation import PRED_LABELS, find_cases, load_ground_truth

ROOT = Path(__file__).resolve().parents[2]
DATASET_ID = 501
DATASET_NAME = f'Dataset{DATASET_ID}_MaxillarySinus'
CONFIGURATION = '3d_fullres'
FOLDS = (0, 1, 2, 3, 4)
BODY_HU = -500.0


def paths(work):
    work = Path(work)
    return dict(raw=work / 'nnUNet_raw', preprocessed=work / 'nnUNet_preprocessed', results=work / 'nnUNet_results')


def environment(work):
    env = dict(os.environ)
    env.update({f'nnUNet_{k}': str(v) for k, v in paths(work).items()})
    env.setdefault('nnUNet_compile', 'f')        # torch.compile needs Triton, which is missing on Windows
    env.setdefault('PYTHONUTF8', '1')
    env['PYTHONUNBUFFERED'] = '1'               # nnU-Net output appears at once in the window and the log
    return env


def tool(venv, name):
    """Path of an nnU-Net program inside its environment."""
    venv = Path(venv)
    for candidate in (venv / 'Scripts' / f'{name}.exe', venv / 'bin' / name):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f'{name} was not found in {venv}. Create that environment and install nnU-Net v2 in it first.')


# ----------------------------------------------------------------------------- prepare
def prepare(dataset, work, *, labels='1,2', progress=print):
    """Write imagesTr/labelsTr/dataset.json; returns the list of case IDs."""
    target = paths(work)['raw'] / DATASET_NAME
    (target / 'imagesTr').mkdir(parents=True, exist_ok=True)
    (target / 'labelsTr').mkdir(parents=True, exist_ok=True)
    found = find_cases(dataset)
    cases = [c for c in found if not c['duplicate_of']]
    done = 0
    for item in cases:
        image_out = target / 'imagesTr' / f"{item['case']}_0000.nii.gz"
        label_out = target / 'labelsTr' / f"{item['case']}.nii.gz"
        if image_out.exists() and label_out.exists():
            continue
        from ..ct_io import load_image
        ct = load_image(item['image'])
        if str(item['image']).lower().endswith('.nii.gz'):
            shutil.copyfile(item['image'], image_out)
        else:
            nib.save(ct, str(image_out))
        gt = load_ground_truth(item['label'], item['image'], labels=labels)
        union = (gt.masks['left'] | gt.masks['right']).astype(np.uint8)
        header = ct.header.copy()
        header.set_data_dtype(np.uint8)
        label = nib.Nifti1Image(union, ct.affine, header)
        label.header.set_slope_inter(1, 0)
        nib.save(label, str(label_out))       # same geometry as the image, as nnU-Net requires
        done += 1
        progress(f'prepared {item["case"]} ({done})')
    (target / 'dataset.json').write_text(json.dumps(dict(
        channel_names={'0': 'CT'}, labels={'background': 0, 'maxillary_sinus': 1},
        numTraining=len(cases), file_ending='.nii.gz',
        description='Maxillary sinus air space (left+right as one label); sides assigned after prediction by the head midline.'),
        indent=2), encoding='utf-8')
    (target / 'cases.json').write_text(json.dumps([c['case'] for c in cases], indent=1), encoding='utf-8')
    duplicates = [c['case'] for c in found if c['duplicate_of']]
    progress(f'{len(cases)} cases in {target}' + (f' (left out as duplicates: {", ".join(duplicates)})' if duplicates else ''))
    return [c['case'] for c in cases]


# ----------------------------------------------------------------------------- plan / train
def _run(command, env, progress):
    """Run an nnU-Net program; its output goes to the window AND to nnunet_work/logs/<time>_<program>.log."""
    progress('> ' + ' '.join(command))
    logs = Path(env['nnUNet_results']).parent / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(command[0]).stem}.log"
    with log.open('w', encoding='utf-8', errors='replace') as stream:
        stream.write(' '.join(command) + '\n')
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in process.stdout:
            sys.stdout.write(line); sys.stdout.flush()
            stream.write(line); stream.flush()
        code = process.wait()
        stream.write(f'\nexit code {code}\n')
    if code:
        raise RuntimeError(f'{Path(command[0]).name} stopped with exit code {code}. Full output: {log}')


def plan(work, venv, *, processes=4, progress=print):
    if (paths(work)['preprocessed'] / DATASET_NAME / 'nnUNetPlans.json').exists():
        progress('plan: already done')
        return
    _run([tool(venv, 'nnUNetv2_plan_and_preprocess'), '-d', str(DATASET_ID), '-c', CONFIGURATION,
          '--verify_dataset_integrity', '-np', str(processes)], environment(work), progress)


EARLY_STOP_TRAINER = 'nnUNetTrainer_SinusEarlyStop'


def install_trainer(venv, progress=print):
    """Copy the early-stopping trainer into the nnU-Net environment (nnUNetv2_train finds it there)."""
    python = next((p for p in (Path(venv) / 'Scripts' / 'python.exe', Path(venv) / 'bin' / 'python') if p.exists()), None)
    if python is None:
        raise FileNotFoundError(f'No Python in {venv}. Create that environment and install nnU-Net v2 in it first.')
    found = subprocess.run([str(python), '-c', 'import nnunetv2, os; print(os.path.dirname(nnunetv2.__file__))'],
                           capture_output=True, text=True)
    if found.returncode or not found.stdout.strip():
        raise RuntimeError('nnunetv2 is not importable in ' + str(venv) + ': ' + found.stderr[-300:])
    target = Path(found.stdout.strip()) / 'training' / 'nnUNetTrainer' / f'{EARLY_STOP_TRAINER}.py'
    source = Path(__file__).with_name('nnunet_earlystop_trainer.py').read_text(encoding='utf-8')
    if not target.exists() or target.read_text(encoding='utf-8') != source:
        target.write_text(source, encoding='utf-8')
        progress(f'installed {EARLY_STOP_TRAINER} into {target.parent}')
    return target


def fold_dir(work, trainer, fold):
    return paths(work)['results'] / DATASET_NAME / f'{trainer}__nnUNetPlans__{CONFIGURATION}' / f'fold_{fold}'


def train(work, venv, *, trainer='nnUNetTrainer', folds=FOLDS, progress=print):
    for fold in folds:
        folder = fold_dir(work, trainer, fold)
        if (folder / 'checkpoint_final.pth').exists() and (folder / 'validation' / 'summary.json').exists():
            progress(f'fold {fold}: finished')
            continue
        command = [tool(venv, 'nnUNetv2_train'), str(DATASET_ID), CONFIGURATION, str(fold), '-tr', trainer]
        if (folder / 'checkpoint_final.pth').exists():
            command.append('--val')            # training done, only the validation predictions are missing
        elif (folder / 'checkpoint_latest.pth').exists():
            command.append('--c')              # continue an interrupted training
        started = time.perf_counter()
        _run(command, environment(work), progress)
        progress(f'fold {fold}: done in {(time.perf_counter() - started) / 3600:.1f} h')


# ----------------------------------------------------------------------------- score
def head_midline_x(data, affine, stride=4):
    """RAS x (mm) of the head midline: centre of the 2-98 % soft-tissue extent along x."""
    small = np.asarray(data[::stride, ::stride, ::stride], np.float32) > BODY_HU
    index = np.argwhere(small)
    if not len(index):
        return float(nib.affines.apply_affine(affine, np.array(data.shape) / 2)[0])
    xs = nib.affines.apply_affine(affine, index * stride)[:, 0]
    lo, hi = np.percentile(xs, (2, 98))
    return float((lo + hi) / 2)


def split_sides(prediction, ct_data, affine):
    """One-label prediction -> project labels (1 = patient left, 2 = patient right)."""
    prediction = np.asarray(prediction) > 0
    out = np.zeros(prediction.shape, np.uint8)
    if not prediction.any():
        return out, None
    mid = head_midline_x(ct_data, affine)
    index = np.argwhere(prediction)
    xs = nib.affines.apply_affine(affine, index)[:, 0]
    left = xs < mid                            # RAS: smaller x = patient left
    out[tuple(index[left].T)] = PRED_LABELS['left']
    out[tuple(index[~left].T)] = PRED_LABELS['right']
    return out, mid


def score_predictions(dataset, predictions, out, *, method, note, labels='1,2', details=None, case_details=None,
                      progress=print):
    """One-label predictions {case: path on the original image grid} -> the agent's metrics in ``out``.

    Shared by every supervised baseline (nnU-Net, generic networks) so all of them are scored by
    the same code: patient side by head midline, then ``evaluate`` in 'existing' mode.
    """
    from ..ct_io import load_image
    from ..evaluate import run_evaluation
    out = Path(out)
    cases = {c['case']: c for c in find_cases(dataset) if not c['duplicate_of']}
    found = []
    for case, prediction in sorted(predictions.items()):
        if case not in cases:
            raise ValueError(f'{case}: prediction for a case that is not in the dataset.')
        prediction = Path(prediction)
        run_dir = out / case / 'run'
        target = run_dir / 'maxillary_mask.nii.gz'
        if not target.exists() or target.stat().st_mtime < prediction.stat().st_mtime:
            ct = load_image(cases[case]['image'])
            data = np.asanyarray(nib.load(str(prediction)).dataobj)
            if data.shape != ct.shape[:3]:
                raise ValueError(f'{case}: prediction {data.shape} does not match the CT {ct.shape[:3]}.')
            mask, mid = split_sides(data, np.asanyarray(ct.dataobj), ct.affine)
            run_dir.mkdir(parents=True, exist_ok=True)
            header = ct.header.copy(); header.set_data_dtype(np.uint8)
            image = nib.Nifti1Image(mask, ct.affine, header); image.header.set_slope_inter(1, 0)
            nib.save(image, str(target))
            (run_dir / 'status.json').write_text(json.dumps(dict(status='completed', method=method, midline_x_mm=mid,
                                                                 prediction=str(prediction),
                                                                 **(case_details or {}).get(case, {}))),
                                                 encoding='utf-8')
        found.append(case)
    if not found:
        raise ValueError(f'No predictions to score for {method}.')
    progress(f'scoring {len(found)} cases ({method}) ...')
    summary = run_evaluation(dataset, out, mode='existing', cases=found, labels=labels, progress=None)
    (out / 'method.json').write_text(json.dumps(dict(method=method, scored_cases=len(found), note=note, **(details or {})),
                                                indent=2), encoding='utf-8')
    progress(f'results: {out / "summary.md"}')
    return summary


def score(dataset, work, out, *, trainer='nnUNetTrainer', labels='1,2', folds=FOLDS, method=None, note=None,
          progress=print):
    """Held-out predictions of ``folds`` -> <out>/<case>/run/maxillary_mask.nii.gz, then the agent's metrics."""
    cases = [c['case'] for c in find_cases(dataset) if not c['duplicate_of']]
    predictions, missing = {}, []
    for case in cases:
        prediction = next((fold_dir(work, trainer, f) / 'validation' / f'{case}.nii.gz' for f in folds
                           if (fold_dir(work, trainer, f) / 'validation' / f'{case}.nii.gz').exists()), None)
        if prediction is None:
            missing.append(case)
        else:
            predictions[case] = prediction
    if missing and folds == FOLDS:
        progress(f'{len(missing)} cases have no cross-validation prediction yet (folds still training?): '
                 + ', '.join(missing[:20]) + (' ...' if len(missing) > 20 else ''))
    if not predictions:
        raise ValueError('No nnU-Net validation predictions found. Train at least one fold first.')
    return score_predictions(
        dataset, predictions, out, labels=labels, progress=progress,
        method=method or 'nnU-Net v2 (5-fold cross-validation)',
        note=note or 'Each case is predicted by the fold model that did not train on it. One foreground label; patient side by head midline.',
        details=dict(trainer=trainer, configuration=CONFIGURATION, dataset_id=DATASET_ID, folds=list(folds),
                     cases_without_prediction=missing if folds == FOLDS else []),
        case_details={case: dict(trainer=trainer, configuration=CONFIGURATION, fold=path.parents[1].name)
                      for case, path in predictions.items()})


# ----------------------------------------------------------------------------- label efficiency
FEWSHOT_SIZES = (5, 10, 20, 52)
FEWSHOT_FIRST_FOLD = 5            # extra entries after nnU-Net's own five folds in splits_final.json
FEWSHOT_SEED = 20261113


def fewshot_splits(work, sizes=FEWSHOT_SIZES, seed=FEWSHOT_SEED):
    """Add nested training subsets of fold 0 to splits_final.json; all use fold 0's 26 test cases.

    Returns ({size: fold}, number of fold-0 training cases). Subsets are nested (the 5 cases are in the 10, ...), so the curve
    shows the effect of more labels, not of a different draw. Fold 0 itself = all of its
    training cases.
    """
    path = paths(work)['preprocessed'] / DATASET_NAME / 'splits_final.json'
    if not path.exists():
        raise ValueError(f'{path} is missing: train fold 0 first (nnU-Net writes the splits then).')
    splits = json.loads(path.read_text(encoding='utf-8'))
    base = splits[0]
    order = random.Random(seed).sample(sorted(base['train']), len(base['train']))
    wanted = [dict(train=sorted(order[:n]), val=sorted(base['val'])) for n in sizes if n < len(order)]
    splits = splits[:FEWSHOT_FIRST_FOLD] + wanted
    path.write_text(json.dumps(splits, indent=1), encoding='utf-8')
    return {n: FEWSHOT_FIRST_FOLD + i for i, n in enumerate(n for n in sizes if n < len(order))}, len(base['train'])


def fewshot(dataset, work, venv, out, *, trainer=EARLY_STOP_TRAINER, full_trainer='nnUNetTrainer_250epochs',
            sizes=FEWSHOT_SIZES, labels='1,2', progress=print):
    """Train on 5/10/20/52 labelled cases, test on fold 0's held-out cases, score like the agent."""
    if trainer == EARLY_STOP_TRAINER:
        install_trainer(venv, progress)
    folds, full = fewshot_splits(work, sizes)
    progress(f'label-efficiency curve: {", ".join(f"{n} cases -> fold {f}" for n, f in folds.items())}; '
             f'all {full} training cases = fold 0 ({full_trainer})')
    train(work, venv, trainer=full_trainer, folds=(0,), progress=progress)
    train(work, venv, trainer=trainer, folds=tuple(folds.values()), progress=progress)
    out = Path(out)
    test_note = 'Tested on the held-out cases of fold 0 (the same cases for every size). One label; side by head midline.'
    score(dataset, work, out / f'n{full:03d}', trainer=full_trainer, labels=labels, folds=(0,),
          method=f'nnU-Net v2, {full} training cases', note=test_note, progress=progress)
    for n, fold in folds.items():
        score(dataset, work, out / f'n{n:03d}', trainer=trainer, labels=labels, folds=(fold,),
              method=f'nnU-Net v2, {n} training cases', note=test_note + f' Trainer {trainer}.', progress=progress)
    progress(f'compare with the agent: python -m sinus_vlm.benchmark --merge {out} benchmarks/full_all_models')


def main(argv=None):
    parser = argparse.ArgumentParser(description='nnU-Net v2 5-fold baseline for the maxillary sinus benchmark.')
    parser.add_argument('step', choices=('prepare', 'plan', 'train', 'score', 'all', 'fewshot'))
    parser.add_argument('--fewshot-trainer', default=EARLY_STOP_TRAINER,
                        help='trainer for the 5/10/20/52-case models (epoch time does not depend on the number of cases)')
    parser.add_argument('--dataset', default=str(ROOT / 'NasalSeg'))
    parser.add_argument('--work', default=str(ROOT / 'nnunet_work'), help='nnU-Net raw/preprocessed/results folders')
    parser.add_argument('--venv', default=str(ROOT / '.venv-nnunet'), help='environment with nnunetv2 and PyTorch')
    parser.add_argument('--trainer', default='nnUNetTrainer',
                        help='nnUNetTrainer (1000 epochs, the standard) or e.g. nnUNetTrainer_250epochs')
    parser.add_argument('--folds', default='0,1,2,3,4')
    parser.add_argument('--processes', type=int, default=4, help='CPU processes for preprocessing')
    parser.add_argument('--labels', default='1,2', help='reference label values of the two maxillary sinuses')
    parser.add_argument('--out', default=str(ROOT / 'benchmarks' / 'nnunet_cv'), help='scored results (benchmark layout)')
    args = parser.parse_args(argv)
    folds = tuple(int(f) for f in args.folds.split(','))
    from .. import oplog
    oplog.log('nnunet_baseline', step=args.step, trainer=args.trainer, folds=folds, work=args.work)
    try:
        if args.step in ('prepare', 'all'):
            prepare(args.dataset, args.work, labels=args.labels)
        if args.step in ('plan', 'all'):
            plan(args.work, args.venv, processes=args.processes)
        if args.step in ('train', 'all'):
            train(args.work, args.venv, trainer=args.trainer, folds=folds)
        if args.step in ('score', 'all'):
            score(args.dataset, args.work, args.out, trainer=args.trainer, labels=args.labels, folds=folds)
        if args.step == 'fewshot':
            fewshot(args.dataset, args.work, args.venv, args.out, trainer=args.fewshot_trainer, full_trainer=args.trainer,
                    labels=args.labels)
    except (OSError, ValueError, RuntimeError) as error:
        print('nnU-Net baseline stopped: ' + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
