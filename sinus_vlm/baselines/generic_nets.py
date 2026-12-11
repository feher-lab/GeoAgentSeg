"""Generic 3D segmentation networks as supervised baselines, on exactly the nnU-Net data setup.

    python -m sinus_vlm.baselines.generic_nets --models unet,segresnet,unetr,swinunetr

For each network (3D U-Net, SegResNet, UNETR, Swin UNETR from MONAI):
1. a 2-iteration smoke run checks GPU, memory and the whole train -> predict path;
2. training on fold 0's 104 training cases, prediction of its 26 test cases
   (``generic_nets_train.py``, run with the nnU-Net environment's Python);
3. scoring with the same code and metrics as nnU-Net and the agent
   (``nnunet.score_predictions``) -> benchmarks/generic_nets/<model>/.

Everything that defines the data comes from nnU-Net's own files, so the comparison is on the
same split, images, labels, spacing, patch and normalisation (details in the training script).
Finished models are not trained again; an interrupted model continues from its last epoch.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .nnunet import (DATASET_NAME, _run, environment, paths, score_predictions)

ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = Path(__file__).with_name('generic_nets_train.py')
DEFAULT_MODELS = ('unet', 'segresnet', 'unetr', 'swinunetr')
DISPLAY = {'unet': '3D U-Net (MONAI)', 'segresnet': 'SegResNet (MONAI)', 'unetr': 'UNETR (MONAI)',
           'swinunetr': 'Swin UNETR (MONAI)'}


def venv_python(venv):
    for candidate in (Path(venv) / 'Scripts' / 'python.exe', Path(venv) / 'bin' / 'python'):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f'No Python in {venv}. Create it first with python -m sinus_vlm.baselines.nnunet (installs nnU-Net there).')


def ensure_monai(venv, progress=print):
    """Install MONAI into the nnU-Net environment without touching its PyTorch (--no-deps)."""
    python = venv_python(venv)
    check = subprocess.run([python, '-c', 'import torch, monai; print(torch.__version__, monai.__version__)'],
                           capture_output=True, text=True)
    if check.returncode == 0:
        progress('PyTorch / MONAI: ' + check.stdout.strip())
        return check.stdout.strip()
    torch = subprocess.run([python, '-c', 'import torch; print(torch.__version__)'], capture_output=True, text=True)
    if torch.returncode:
        raise RuntimeError('PyTorch is not importable in ' + str(venv) + ': ' + torch.stderr[-300:])
    major, minor = (int(v) for v in torch.stdout.strip().split('+')[0].split('.')[:2])
    pin = 'monai==1.6.1' if (major, minor) >= (2, 8) else 'monai==1.5.1'
    progress(f'installing {pin} (PyTorch {torch.stdout.strip()} is kept as it is)')
    done = subprocess.run([python, '-m', 'pip', 'install', pin, '--no-deps'])
    if done.returncode:
        raise RuntimeError(f'pip install {pin} failed.')
    return ensure_monai(venv, progress)


def build_config(work, out_file):
    """Everything the training script needs, read from nnU-Net's files (split, plans, fingerprint)."""
    p = paths(work)
    raw = p['raw'] / DATASET_NAME
    pre = p['preprocessed'] / DATASET_NAME
    split = json.loads((pre / 'splits_final.json').read_text(encoding='utf-8'))[0]
    plans = json.loads((pre / 'nnUNetPlans.json').read_text(encoding='utf-8'))
    fingerprint = json.loads((pre / 'dataset_fingerprint.json').read_text(encoding='utf-8'))
    full = plans['configurations']['3d_fullres']
    if plans.get('transpose_forward', [0, 1, 2]) != [0, 1, 2]:
        raise ValueError('nnU-Net transposed the axes of this dataset; the spacing mapping below assumes it did not.')
    spacing_zyx, patch_zyx = full['spacing'], full['patch_size']
    patch_xyz = [int(patch_zyx[2]), int(patch_zyx[1]), int(-(-int(patch_zyx[0]) // 32) * 32)]   # z up to x32
    intensity = fingerprint['foreground_intensity_properties_per_channel']['0']
    cases = sorted(set(split['train']) | set(split['val']))
    config = dict(
        source=dict(splits=str(pre / 'splits_final.json'), plans=str(pre / 'nnUNetPlans.json'),
                    fingerprint=str(pre / 'dataset_fingerprint.json'), split_entry=0),
        train=sorted(split['train']), test=sorted(split['val']),
        images={c: str(raw / 'imagesTr' / f'{c}_0000.nii.gz') for c in cases},
        labels={c: str(raw / 'labelsTr' / f'{c}.nii.gz') for c in cases},
        spacing_xyz=[float(spacing_zyx[2]), float(spacing_zyx[1]), float(spacing_zyx[0])],
        patch_xyz=patch_xyz, nnunet_patch_zyx=list(patch_zyx),
        clip=[float(intensity['percentile_00_5']), float(intensity['percentile_99_5'])],
        mean=float(intensity['mean']), std=float(intensity['std']))
    missing = [c for c in cases if not Path(config['images'][c]).exists() or not Path(config['labels'][c]).exists()]
    if missing:
        raise ValueError('nnU-Net raw files are missing for: ' + ', '.join(missing[:10]))
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    Path(out_file).write_text(json.dumps(config, indent=1), encoding='utf-8')
    return config


def finished(folder, config):
    return all((Path(folder) / 'predictions' / f'{c}.nii.gz').exists() for c in config['test'])


def run(dataset, work, venv, out, *, models=DEFAULT_MODELS, labels='1,2', smoke=True, progress=print):
    work, out = Path(work), Path(out)
    ensure_monai(venv, progress)
    base = work / 'generic_nets'
    config_file = base / 'config.json'
    config = build_config(work, config_file)
    progress(f"split: {len(config['train'])} training / {len(config['test'])} test cases (nnU-Net fold 0); "
             f"spacing {config['spacing_xyz']} mm; patch {config['patch_xyz']}")
    python = venv_python(venv)
    env = environment(work)
    failed = []
    for name in models:
        folder = base / name
        if not finished(folder, config):
            command = [python, str(TRAIN_SCRIPT), '--config', str(config_file), '--model', name, '--out', str(folder)]
            try:
                if smoke and not (folder / 'checkpoint_latest.pt').exists():
                    _run(command + ['--smoke'], env, progress)
                _run(command, env, progress)
            except RuntimeError as error:          # one network failing must not stop the others
                progress(f'{name} stopped: {error}')
                failed.append(name)
                continue
        training = {}
        try:
            training = json.loads((folder / 'training.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            pass
        score_predictions(
            dataset, {c: folder / 'predictions' / f'{c}.nii.gz' for c in config['test']}, out / name,
            labels=labels, progress=progress, method=DISPLAY[name],
            note=('Trained on nnU-Net fold 0 (104 cases), tested on its 26 held-out cases; nnU-Net spacing, patch '
                  'and CT normalisation; same early-stopping rule; one label, patient side by head midline.'),
            details=dict(model=name, training=training, config=str(config_file)))
    if failed:
        raise RuntimeError('not finished: ' + ', '.join(failed) + ' (see nnunet_work/logs)')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description='Generic 3D segmentation networks on the nnU-Net split.')
    parser.add_argument('--dataset', default=str(ROOT / 'NasalSeg'))
    parser.add_argument('--work', default=str(ROOT / 'nnunet_work'))
    parser.add_argument('--venv', default=str(ROOT / '.venv-nnunet'))
    parser.add_argument('--out', default=str(ROOT / 'benchmarks' / 'generic_nets'))
    parser.add_argument('--models', default=','.join(DEFAULT_MODELS), help='comma-separated: ' + ', '.join(DEFAULT_MODELS))
    parser.add_argument('--labels', default='1,2')
    parser.add_argument('--no-smoke', action='store_true', help='skip the 2-iteration check before each model')
    args = parser.parse_args(argv)
    models = [m.strip() for m in args.models.split(',') if m.strip()]
    unknown = [m for m in models if m not in DISPLAY]
    if unknown:
        parser.error('unknown model(s): ' + ', '.join(unknown))
    from .. import oplog
    oplog.log('generic_nets_baseline', models=models, work=args.work)
    try:
        run(args.dataset, args.work, args.venv, args.out, models=models, labels=args.labels, smoke=not args.no_smoke)
    except (OSError, ValueError, RuntimeError) as error:
        print('Generic-network baseline stopped: ' + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
