"""Train and apply one standard 3D segmentation network (MONAI) on the nnU-Net split.

Run by ``sinus_vlm.baselines.generic_nets`` with the Python of the nnU-Net environment
(``.venv-nnunet``: PyTorch with CUDA + MONAI). It does not import sinus_vlm.

    python generic_nets_train.py --config <config.json> --model unet --out <folder> [--smoke]

The same data configuration as the nnU-Net baseline, taken from nnU-Net's own files:
- split: fold 0 of splits_final.json (104 training cases, 26 held-out test cases);
- images and one-label masks: nnUNet_raw/Dataset501 (left + right sinus = 1);
- target spacing and patch size: nnUNetPlans.json, 3d_fullres (patch z rounded up to a
  multiple of 32 so that every network accepts it);
- intensity normalisation: nnU-Net's CTNormalization with the dataset fingerprint (clip to
  the 0.5/99.5 % foreground percentiles, subtract the mean, divide by the std);
- training length: an "epoch" is 250 iterations (as in nnU-Net), at most 250 epochs, and
  the same early-stopping rule as the nnU-Net few-label models (training loss only: after
  at least 50 epochs stop when the smoothed loss improved by < 0.002 in 20 epochs). The
  test cases are never used during training; the final weights are used.
- inference: sliding window, 50 % overlap, Gaussian weighting, mirroring over all three
  axes (as nnU-Net's validation predictions), resampled back to the original image grid.
The augmentation is a standard MONAI recipe (flips, small affine, intensity), not nnU-Net's.

Output in --out: checkpoint_latest.pt / checkpoint_final.pt, training_log.csv,
predictions/<case>.nii.gz (0/1 on the original image grid), run.json. Interrupted training
continues from checkpoint_latest.pt.
"""
import argparse
import csv
import inspect
import json
import random
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ITERATIONS_PER_EPOCH = 250
MAX_EPOCHS = 250
MIN_EPOCHS = 50
PATIENCE = 20
MIN_DELTA = 0.002
SEED = 20261117
# 2: one data-loading thread (random transforms are not thread-safe); checkpoints of version 1 are discarded
DATA_VERSION = 2

# name -> (display name, optimizer, base learning rate, patch override (x, y, z) or None)
MODELS = {
    'unet': ('3D U-Net (MONAI)', 'sgd', 1e-2, None),
    'segresnet': ('SegResNet (MONAI)', 'adamw', 2e-4, None),
    'unetr': ('UNETR (MONAI)', 'adamw', 1e-4, None),
    'swinunetr': ('Swin UNETR (MONAI)', 'adamw', 1e-4, (128, 128, 64)),
}


def should_stop(losses, *, min_epochs=MIN_EPOCHS, patience=PATIENCE, min_delta=MIN_DELTA):
    """The same rule as nnunet_earlystop_trainer.should_stop (lower loss = better)."""
    if len(losses) < max(min_epochs, patience + 5):
        return False, None
    ema, value = [], None
    for loss in losses:
        value = float(loss) if value is None else 0.9 * value + 0.1 * float(loss)
        ema.append(value)
    improvement = min(ema[:-patience]) - min(ema[-patience:])
    return improvement < min_delta, improvement


def poly_lr(base, epoch, max_epochs=MAX_EPOCHS):
    return base * (1 - epoch / max_epochs) ** 0.9


def patch_for(name, config):
    override = MODELS[name][3]
    return tuple(override) if override else tuple(config['patch_xyz'])


def build_model(name, patch):
    from monai.networks import nets
    if name == 'unet':
        return nets.UNet(spatial_dims=3, in_channels=1, out_channels=2, channels=(32, 64, 128, 256, 320),
                         strides=(2, 2, 2, 2), num_res_units=2, norm='instance')
    if name == 'segresnet':
        return nets.SegResNet(spatial_dims=3, init_filters=32, in_channels=1, out_channels=2,
                              blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1))
    if name == 'unetr':
        return nets.UNETR(in_channels=1, out_channels=2, img_size=patch, feature_size=16, hidden_size=768,
                          mlp_dim=3072, num_heads=12, norm_name='instance', res_block=True)
    if name == 'swinunetr':
        kwargs = dict(in_channels=1, out_channels=2, feature_size=48, use_checkpoint=True)
        if 'img_size' in inspect.signature(nets.SwinUNETR.__init__).parameters:   # older MONAI
            kwargs['img_size'] = patch
        return nets.SwinUNETR(**kwargs)
    raise ValueError(f'unknown model {name}')


def base_transforms(config, keys):
    from monai import transforms as T
    image = keys[0]
    return [
        T.LoadImaged(keys=keys, image_only=True),
        T.EnsureChannelFirstd(keys=keys),
        T.Orientationd(keys=keys, axcodes='RAS'),
        T.Spacingd(keys=keys, pixdim=tuple(config['spacing_xyz']),
                   mode=('bilinear', 'nearest')[:len(keys)]),
        T.ScaleIntensityRanged(keys=[image], a_min=config['clip'][0], a_max=config['clip'][1],
                               b_min=config['clip'][0], b_max=config['clip'][1], clip=True),
        T.NormalizeIntensityd(keys=[image], subtrahend=config['mean'], divisor=config['std']),
    ]


def train_transforms(config, patch):
    from monai import transforms as T
    keys = ['image', 'label']
    return T.Compose(base_transforms(config, keys) + [
        T.EnsureTyped(keys=keys, track_meta=False),
        T.SpatialPadd(keys=keys, spatial_size=patch),
        T.RandCropByPosNegLabeld(keys=keys, label_key='label', spatial_size=patch, pos=1, neg=2, num_samples=1,
                                 image_key='image', image_threshold=-1e9),
        T.RandAffined(keys=keys, prob=0.2, rotate_range=(0.26, 0.26, 0.26), scale_range=(0.15, 0.15, 0.15),
                      mode=('bilinear', 'nearest'), padding_mode='border'),
        T.RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
        T.RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
        T.RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
        T.RandScaleIntensityd(keys=['image'], factors=0.1, prob=0.15),
        T.RandShiftIntensityd(keys=['image'], offsets=0.1, prob=0.15),
        T.RandGaussianNoised(keys=['image'], std=0.1, prob=0.1),
    ])


def make_loader(config, patch, cases, *, batch_size=2, workers=4):
    """Cached volumes; the random augmentation runs in ONE background thread.

    MONAI's random transforms keep their random draw on the transform object between
    ``randomize`` and ``__call__``; several worker threads sharing one object mix up their
    draws (crop centres of one volume applied to another, different affine parameters for
    image and label). So no thread workers: ``workers`` only parallelises the caching.
    """
    from monai.data import CacheDataset, ThreadDataLoader
    items = [dict(image=config['images'][c], label=config['labels'][c]) for c in cases]
    dataset = CacheDataset(items, transform=train_transforms(config, patch), cache_rate=1.0, num_workers=workers,
                           progress=False)
    return ThreadDataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, buffer_size=4,
                            drop_last=True)


def infinite(loader):
    """Endless batches; a pass that ends early (a failed batch inside the loader thread) stops training."""
    expected = len(loader)
    while True:
        count = 0
        for batch in loader:
            count += 1
            yield batch
        if count < expected:
            raise RuntimeError(f'the data loader delivered {count} of {expected} batches - see the error above')


def load_state(path, model, optimizer, scaler):
    state = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    if optimizer is not None and 'optimizer' in state:
        optimizer.load_state_dict(state['optimizer'])
    if scaler is not None and 'scaler' in state:
        scaler.load_state_dict(state['scaler'])
    return state


def train(config, name, out, *, smoke=False, log=print):
    out.mkdir(parents=True, exist_ok=True)
    final = out / 'checkpoint_final.pt'
    if final.exists() and not smoke:
        log('training already finished')
        return
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    from monai.losses import DiceCELoss
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')
    patch = patch_for(name, config)
    _, optimizer_name, base_lr, _ = MODELS[name]
    model = build_model(name, patch).to(device)
    if optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=base_lr, momentum=0.99, nesterov=True, weight_decay=3e-5)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler('cuda')
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    cases = config['train'][:2] if smoke else config['train']
    batch_size = 2
    loader = make_loader(config, patch, cases, batch_size=batch_size, workers=0 if smoke else 4)
    losses, epoch = [], 0
    latest = out / 'checkpoint_latest.pt'
    if latest.exists() and not smoke:
        version = torch.load(latest, map_location='cpu', weights_only=False).get('data_version')
        if version != DATA_VERSION:
            for old in (latest, out / 'training_log.csv'):
                if old.exists():
                    old.replace(old.with_name(f'{old.stem}_discarded_v{version or 1}{old.suffix}'))
            log('an earlier run used the old data loading (thread workers); starting this model again')
    if latest.exists() and not smoke:
        state = load_state(latest, model, optimizer, scaler)
        losses, epoch = list(state['losses']), int(state['epoch'])
        log(f'continuing after epoch {epoch}')
    iterations = 2 if smoke else ITERATIONS_PER_EPOCH
    log_path = out / ('smoke_log.csv' if smoke else 'training_log.csv')
    stream = infinite(loader)
    stop_reason = 'maximum epochs'
    while epoch < (1 if smoke else MAX_EPOCHS):
        lr = poly_lr(base_lr, epoch)
        for group in optimizer.param_groups:
            group['lr'] = lr
        model.train()
        started, total = time.perf_counter(), 0.0
        for _ in range(iterations):
            batch = next(stream)
            x, y = batch['image'].to(device), batch['label'].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
        epoch += 1
        losses.append(total / iterations)
        seconds = time.perf_counter() - started
        stop, improvement = should_stop(losses)
        new = not log_path.exists()
        with log_path.open('a', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(['epoch', 'train_loss', 'lr', 'seconds', 'improvement_last_20'])
            writer.writerow([epoch, round(losses[-1], 5), f'{lr:.6g}', round(seconds, 1),
                             '' if improvement is None else round(improvement, 5)])
        log(f'epoch {epoch}: train loss {losses[-1]:.4f}, lr {lr:.2e}, {seconds:.0f} s')
        if smoke:
            break
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        epoch=epoch, losses=losses, data_version=DATA_VERSION), latest)
        if stop and not smoke:
            stop_reason = f'early stop: smoothed training loss improved by {improvement:.4f} (< {MIN_DELTA}) in {PATIENCE} epochs'
            log('EARLY STOP after epoch %d (%s)' % (epoch, stop_reason))
            break
    if smoke:
        torch.save(dict(model=model.state_dict()), out / 'checkpoint_smoke.pt')
        return
    torch.save(dict(model=model.state_dict(), epoch=epoch, losses=losses), final)
    (out / 'training.json').write_text(json.dumps(dict(model=name, display=MODELS[name][0], epochs=epoch,
                                                       stop_reason=stop_reason, optimizer=optimizer_name,
                                                       base_lr=base_lr, batch_size=batch_size, patch_xyz=list(patch),
                                                       iterations_per_epoch=ITERATIONS_PER_EPOCH, data_version=DATA_VERSION),
                                                  indent=2), encoding='utf-8')


def predict(config, name, out, *, smoke=False, log=print):
    from monai import transforms as T
    from monai.data import MetaTensor
    from monai.inferers import sliding_window_inference
    device = torch.device('cuda')
    patch = patch_for(name, config)
    model = build_model(name, patch).to(device)
    weights = out / ('checkpoint_smoke.pt' if smoke else 'checkpoint_final.pt')
    load_state(weights, model, None, None)
    model.eval()
    prepare = T.Compose(base_transforms(config, ['image']))
    invert = T.Invertd(keys='pred', transform=prepare, orig_keys='image', nearest_interp=False, to_tensor=True)
    target = out / ('smoke_predictions' if smoke else 'predictions')
    target.mkdir(parents=True, exist_ok=True)
    cases = config['test'][:1] if smoke else config['test']
    flips = [()] if smoke else [(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]
    for index, case in enumerate(cases, 1):
        path = target / f'{case}.nii.gz'
        if path.exists() and not smoke:
            continue
        started = time.perf_counter()
        data = prepare({'image': config['images'][case]})
        image = data['image']
        x = image.unsqueeze(0).to(device)
        probabilities = None
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for axes in flips:
                inputs = torch.flip(x, axes) if axes else x
                logits = sliding_window_inference(inputs.as_tensor() if hasattr(inputs, 'as_tensor') else inputs,
                                                  roi_size=patch, sw_batch_size=2, predictor=model, overlap=0.5,
                                                  mode='gaussian')
                soft = torch.softmax(logits.float(), dim=1)
                soft = torch.flip(soft, axes) if axes else soft
                probabilities = soft if probabilities is None else probabilities + soft
        probabilities = (probabilities / len(flips))[0].cpu()
        pred = MetaTensor(probabilities, meta=image.meta)
        inverted = invert({'image': image, 'pred': pred})['pred']
        labels = torch.argmax(torch.as_tensor(inverted), dim=0).numpy().astype(np.uint8)
        original = nib.load(config['images'][case])
        if labels.shape != original.shape[:3]:
            raise ValueError(f'{case}: prediction {labels.shape} does not match the image {original.shape[:3]}')
        header = original.header.copy(); header.set_data_dtype(np.uint8)
        result = nib.Nifti1Image(labels, original.affine, header); result.header.set_slope_inter(1, 0)
        nib.save(result, str(path))
        log(f'predicted {case} ({index}/{len(cases)}, {time.perf_counter() - started:.0f} s)')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--config', required=True)
    parser.add_argument('--model', required=True, choices=sorted(MODELS))
    parser.add_argument('--out', required=True)
    parser.add_argument('--smoke', action='store_true', help='2 iterations on 2 cases + 1 prediction, to check the setup')
    args = parser.parse_args(argv)

    def log(message):
        print(f'[{args.model}] {message}', flush=True)
    if not torch.cuda.is_available():
        log('PyTorch sees no CUDA GPU; stopping.')
        return 2
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    out = Path(args.out)
    started = time.perf_counter()
    try:
        train(config, args.model, out, smoke=args.smoke, log=log)
        predict(config, args.model, out, smoke=args.smoke, log=log)
    except torch.cuda.OutOfMemoryError:
        log('CUDA out of memory: lower the patch size for this model in generic_nets_train.MODELS.')
        return 3
    if not args.smoke:
        (out / 'run.json').write_text(json.dumps(dict(model=args.model, finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                                                      seconds=round(time.perf_counter() - started),
                                                      torch=torch.__version__, gpu=torch.cuda.get_device_name(0)),
                                                 indent=2), encoding='utf-8')
    log('smoke test passed' if args.smoke else 'done')
    return 0


if __name__ == '__main__':
    sys.exit(main())
