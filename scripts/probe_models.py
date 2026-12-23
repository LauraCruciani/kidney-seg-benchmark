#!/usr/bin/env python3
"""For each benchmark trainer: parameters, peak GPU memory and time per training iteration
(forward + backward + step with AMP, plans batch and patch). Useful to estimate training time and GPU needs.
PROBE_BATCH=1 overrides the batch size.

Usage:  python scripts/probe_models.py [--iters 20] [--only SUBSTRING ...]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
torch.backends.cudnn.benchmark = True  # as in nnUNetv2_train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'trainers'))
import benchmark_trainers as bt  # noqa: E402
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager  # noqa: E402

DEFAULT = [('nnUNetTrainerBench', 'nnUNetPlans'), ('nnUNetTrainerBench', 'nnUNetResEncUNetMPlans'),
           ('nnUNetTrainerBench_ResUNetDS', 'nnUNetPlans'), ('nnUNetTrainerBench_MedNeXtB', 'nnUNetPlans'),
           ('nnUNetTrainerBench_MedNeXtM', 'nnUNetPlans'), ('nnUNetTrainerBench_SwinUNETR', 'nnUNetPlans'),
           ('nnUNetTrainerBench_SkelRecall', 'nnUNetResEncUNetMPlans'),
           ('nnUNetTrainerBench_clDice', 'nnUNetResEncUNetMPlans')]


def probe(trainer_name, plans_name, iters):
    base = Path(os.environ['nnUNet_preprocessed']) / os.environ.get('DATASET_NAME', 'Dataset501_KiPA')
    plans = json.load(open(base / f'{plans_name}.json'))
    plans['continue_training'] = False
    dataset_json = json.load(open(base / 'dataset.json'))
    cls = getattr(bt, trainer_name)
    os.environ.setdefault('nnUNet_results', '/tmp/probe_results')
    tr = cls(plans, '3d_fullres', 0, dataset_json, torch.device('cuda'))
    tr.initialize()
    net, loss_fn = tr.network, tr.loss
    patch = tr.configuration_manager.patch_size
    bs = int(os.environ.get('PROBE_BATCH', tr.batch_size))
    nparams = sum(p.numel() for p in net.parameters()) / 1e6
    x = torch.randn(bs, 1, *patch, device='cuda')
    scales = tr._get_deep_supervision_scales()
    seg = torch.randint(0, 5, (bs, 1, *patch), device='cuda').float()
    if scales is None:
        target = seg
    else:
        target = [torch.nn.functional.interpolate(seg, scale_factor=s, mode='nearest') if s[0] != 1 else seg
                  for s in scales]
    torch.cuda.reset_peak_memory_stats()
    net.train()
    times = []
    for i in range(iters):
        torch.cuda.synchronize(); t0 = time.time()
        tr.optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', enabled=True):
            out = net(x)
            l = loss_fn(out, target)
        tr.grad_scaler.scale(l).backward()
        tr.grad_scaler.step(tr.optimizer); tr.grad_scaler.update()
        torch.cuda.synchronize(); times.append(time.time() - t0)
    t = sorted(times[3:])[len(times[3:]) // 2]
    res = {'trainer': trainer_name, 'plans': plans_name, 'patch': patch, 'batch': bs,
           'params_M': round(nparams, 1), 'peak_mem_GB': round(torch.cuda.max_memory_allocated() / 1e9, 2),
           's_per_iter': round(t, 3), 'h_per_100_epochs(250 it)': round(t * 250 * 100 / 3600, 1)}
    del tr, net, x, target, out, l
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--only', nargs='*', help='substrings of the trainers to probe')
    a = ap.parse_args()
    for tname, pname in DEFAULT:
        if a.only and not any(s in f'{tname} {pname}' for s in a.only):
            continue
        try:
            print(json.dumps(probe(tname, pname, a.iters)), flush=True)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps({'trainer': tname, 'plans': pname, 'error': 'OOM (not enough GPU memory)'}),
                  flush=True)
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(json.dumps({'trainer': tname, 'plans': pname, 'error': repr(e)[:300]}), flush=True)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
