#!/usr/bin/env python3
"""ResUNet-DS trained with a plain MONAI pipeline (outside nnU-Net), on the same 5-fold splits.

This is the "typical research-code" baseline: MONAI transforms and augmentation, isotropic resampling, 96^3
patches, DiceCE with deep supervision (weights 1, 0.5, 0.25, 0.125), AdamW 1e-4, ReduceLROnPlateau, early
stopping, sliding-window inference. It is set up so that its numbers are comparable with the nnU-Net models:
  * images are resampled exactly ONCE, starting from the original files in nnUNet_raw;
  * the same 5-fold splits as nnU-Net (splits_final.json) are used. The LR scheduler, early stopping and
    checkpoint selection use an INNER validation split taken from the training cases of the fold; the cases of
    the held-out fold are only used for the final predictions;
  * predictions are mapped back to the original image space and written as fold_X/validation/CASE.nii.gz,
    exactly like nnU-Net, so scripts/benchmark_report.py evaluates them in the same way.

Usage:
  python scripts/monai_baseline.py --fold 0 [--epochs 150] [--spacing 1.0]
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.data import CacheDataset, DataLoader, Dataset, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import (AsDiscrete, AsDiscreted, Compose, EnsureChannelFirstd, EnsureTyped, Invertd,
                              LoadImaged, Orientationd, RandAdjustContrastd, RandAffined, RandCropByPosNegLabeld,
                              RandFlipd, RandGaussianNoised, RandGaussianSmoothd, SaveImaged,
                              ScaleIntensityRangePercentilesd, Spacingd, SpatialPadd)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'trainers'))
from benchmark_trainers import ResUNetDS  # noqa: E402

PATCH = (96, 96, 96)
DS_WEIGHTS = (1.0, 0.5, 0.25, 0.125)
NUM_CLASSES = 5


def get_args():
    ds = os.environ.get('DATASET_NAME', 'Dataset501_KiPA')
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--spacing', type=float, default=1.0, help='isotropic target spacing in mm')
    ap.add_argument('--patience', type=int, default=25)
    ap.add_argument('--inner_val_fraction', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--raw', default=os.path.join(os.environ.get('nnUNet_raw', ''), ds))
    ap.add_argument('--splits', default=os.path.join(os.environ.get('nnUNet_preprocessed', ''), ds,
                                                     'splits_final.json'))
    ap.add_argument('--out', default=os.path.join(os.environ.get('nnUNet_results', 'results'), ds,
                                                  'MONAI_ResUNetDS'))
    return ap.parse_args()


def case(raw, cid):
    return {'image': os.path.join(raw, 'imagesTr', f'{cid}_0000.nii.gz'),
            'label': os.path.join(raw, 'labelsTr', f'{cid}.nii.gz'), 'id': cid}


def main():
    a = get_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device('cuda')
    out = Path(a.out) / f'fold_{a.fold}'
    (out / 'validation').mkdir(parents=True, exist_ok=True)

    split = json.load(open(a.splits))[a.fold]
    train_ids, test_ids = list(split['train']), list(split['val'])
    rng = np.random.default_rng(a.seed + a.fold)
    rng.shuffle(train_ids)
    n_inner = max(1, round(len(train_ids) * a.inner_val_fraction))
    inner_ids, fit_ids = train_ids[:n_inner], train_ids[n_inner:]
    json.dump({'fit': fit_ids, 'inner_val': inner_ids, 'test': test_ids}, open(out / 'split_used.json', 'w'), indent=1)
    print(f'fold {a.fold}: {len(fit_ids)} train, {len(inner_ids)} inner validation, {len(test_ids)} held-out')

    common = [LoadImaged(keys=['image', 'label']), EnsureChannelFirstd(keys=['image', 'label']),
              Orientationd(keys=['image', 'label'], axcodes='RAS'),
              Spacingd(keys=['image', 'label'], pixdim=(a.spacing,) * 3, mode=('bilinear', 'nearest')),
              ScaleIntensityRangePercentilesd(keys=['image'], lower=1, upper=99, b_min=0.0, b_max=1.0, clip=True),
              SpatialPadd(keys=['image', 'label'], spatial_size=PATCH, mode='constant')]
    train_tf = Compose(common + [
        RandCropByPosNegLabeld(keys=['image', 'label'], label_key='label', spatial_size=PATCH, pos=2, neg=1,
                               num_samples=2, image_key='image', image_threshold=0.0, allow_smaller=False),
        RandFlipd(keys=['image', 'label'], spatial_axis=0, prob=0.5),
        RandFlipd(keys=['image', 'label'], spatial_axis=1, prob=0.5),
        RandFlipd(keys=['image', 'label'], spatial_axis=2, prob=0.5),
        RandAffined(keys=['image', 'label'], prob=0.35, rotate_range=(0.15,) * 3, scale_range=(0.10,) * 3,
                    mode=('bilinear', 'nearest'), padding_mode='border'),
        RandGaussianNoised(keys=['image'], prob=0.15, mean=0.0, std=0.03),
        RandAdjustContrastd(keys=['image'], prob=0.20, gamma=(0.8, 1.2)),
        RandGaussianSmoothd(keys=['image'], prob=0.10, sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),
        EnsureTyped(keys=['image', 'label'], dtype=(torch.float32, torch.int64))])
    val_tf = Compose(common + [EnsureTyped(keys=['image', 'label'], dtype=(torch.float32, torch.int64))])

    # the deterministic part is cached (volumes at 1 mm are small)
    train_ds = CacheDataset([case(a.raw, c) for c in fit_ids], train_tf, cache_rate=1.0, num_workers=a.workers)
    inner_ds = CacheDataset([case(a.raw, c) for c in inner_ids], val_tf, cache_rate=1.0, num_workers=a.workers)
    train_dl = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=a.workers, pin_memory=True)
    inner_dl = DataLoader(inner_ds, batch_size=1, shuffle=False, num_workers=2)

    model = ResUNetDS(1, NUM_CLASSES, deep_supervision=True).to(dev)
    crit = DiceCELoss(include_background=True, to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=7, min_lr=1e-6)
    dice_metric = DiceMetric(include_background=False, reduction='mean')
    post_pred = AsDiscrete(argmax=True, to_onehot=NUM_CLASSES)
    post_lab = AsDiscrete(to_onehot=NUM_CLASSES)

    def ds_loss(outputs, target):
        total = 0.0
        for o, w in zip(outputs, DS_WEIGHTS):
            t = F.interpolate(target.float(), size=o.shape[2:], mode='nearest').long()
            total = total + w * crit(o, t)
        return total / sum(DS_WEIGHTS)

    def predictor(x):
        model.deep_supervision = False
        try:
            return model(x)
        finally:
            model.deep_supervision = True

    best, best_epoch, wait, log = -1.0, 0, 0, []
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        run = 0.0
        for b in train_dl:
            x, y = b['image'].to(dev), b['label'].to(dev)
            opt.zero_grad(set_to_none=True)
            loss = ds_loss(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
            opt.step()
            run += loss.item()
        model.eval()
        dice_metric.reset()
        with torch.no_grad():
            for b in inner_dl:
                x, y = b['image'].to(dev), b['label'].to(dev)
                logits = sliding_window_inference(x, PATCH, 1, predictor, overlap=0.5, mode='gaussian')
                dice_metric([post_pred(i) for i in decollate_batch(logits)], [post_lab(i) for i in decollate_batch(y)])
        md = dice_metric.aggregate().item()
        sched.step(md)
        rec = {'epoch': epoch, 'train_loss': run / len(train_dl), 'inner_val_dice': md,
               'lr': opt.param_groups[0]['lr'], 'time_s': time.time() - t0}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if md > best + 1e-4:
            best, best_epoch, wait = md, epoch, 0
            torch.save({'epoch': epoch, 'model': model.state_dict(), 'inner_val_dice': md}, out / 'checkpoint_best.pth')
        else:
            wait += 1
            if wait >= a.patience:
                print('early stopping')
                break
    json.dump({'log': log, 'best_epoch': best_epoch, 'best_inner_dice': best}, open(out / 'training_log.json', 'w'))

    # ---------- prediction of the held-out fold, mapped back to the original image space ----------
    model.load_state_dict(torch.load(out / 'checkpoint_best.pth', map_location=dev)['model'])
    model.eval()
    test_tf = Compose([LoadImaged(keys=['image']), EnsureChannelFirstd(keys=['image']),
                       Orientationd(keys=['image'], axcodes='RAS'),
                       Spacingd(keys=['image'], pixdim=(a.spacing,) * 3, mode='bilinear'),
                       ScaleIntensityRangePercentilesd(keys=['image'], lower=1, upper=99, b_min=0.0, b_max=1.0,
                                                       clip=True),
                       SpatialPadd(keys=['image'], spatial_size=PATCH, mode='constant'),
                       EnsureTyped(keys=['image'], dtype=torch.float32)])
    post = Compose([AsDiscreted(keys='pred', argmax=True),
                    Invertd(keys='pred', transform=test_tf, orig_keys='image', nearest_interp=True,
                            to_tensor=True),
                    SaveImaged(keys='pred', output_dir=str(out / 'validation'), output_postfix='',
                               separate_folder=False, resample=False, output_dtype=np.uint8, print_log=False)])
    test_ds = Dataset([{'image': case(a.raw, c)['image']} for c in test_ids], test_tf)
    with torch.no_grad():
        for d in DataLoader(test_ds, batch_size=1, num_workers=2):
            d['pred'] = sliding_window_inference(d['image'].to(dev), PATCH, 1, predictor, overlap=0.5,
                                                 mode='gaussian')
            for item in decollate_batch(d):
                post(item)
    # SaveImaged keeps the image name (CASE_0000.nii.gz): rename like the labels (CASE.nii.gz)
    for f in (out / 'validation').glob('*_0000.nii.gz'):
        f.rename(f.with_name(f.name.replace('_0000.nii.gz', '.nii.gz')))
    print(f'Done. Best epoch (inner validation): {best_epoch}, Dice {best:.4f}. Predictions: {out / "validation"}')


if __name__ == '__main__':
    main()
