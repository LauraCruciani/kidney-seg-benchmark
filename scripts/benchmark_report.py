#!/usr/bin/env python3
"""Benchmark report: collects the out-of-fold predictions (5-fold CV) of every model, computes per-case and
per-class metrics, compares each model with a baseline (paired Wilcoxon signed-rank test + Holm correction) and
reports costs (parameters, time per epoch).

Usage:
  python scripts/benchmark_report.py [--results DIR [DIR=tag ...]] [--baseline nnUNetTrainerBench__nnUNetPlans]
                                     [--out results/benchmark] [--include_incomplete]
Every folder in the results directory that has fold_*/validation is included (nnU-Net models and MONAI_ResUNetDS).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate_case  # noqa: E402

PRETTY = {
    'nnUNetTrainerBench__nnUNetPlans': 'nnU-Net (U-Net)',
    'nnUNetTrainerBench__nnUNetResEncUNetMPlans': 'nnU-Net ResEnc M',
    'nnUNetTrainerBench__nnUNetResEncUNetLPlans': 'nnU-Net ResEnc L',
    'nnUNetTrainerBench_SkelRecall__nnUNetResEncUNetMPlans': 'ResEnc M + Skeleton Recall',
    'nnUNetTrainerBench_clDice__nnUNetResEncUNetMPlans': 'ResEnc M + clDice',
    'nnUNetTrainerBench_ResUNetDS__nnUNetPlans': 'ResUNet-DS (nnU-Net pipeline)',
    'nnUNetTrainerBench_MedNeXtB__nnUNetPlans': 'MedNeXt-B',
    'nnUNetTrainerBench_MedNeXtM__nnUNetPlans': 'MedNeXt-M',
    'nnUNetTrainerBench_MedNeXtL__nnUNetPlans': 'MedNeXt-L',
    'nnUNetTrainerBench_SwinUNETR__nnUNetPlans': 'SwinUNETR-v2',
    'MONAI_ResUNetDS': 'ResUNet-DS (MONAI pipeline)',
}
LABEL = {}  # display name in the report, filled in main()
CLASSES = ['kidney', 'tumor', 'renal_artery', 'renal_vein']
NAMES = {'kidney': 'kidney', 'tumor': 'tumor', 'renal_artery': 'artery', 'renal_vein': 'vein'}


def _eval(args):
    gt, pred, labels = args
    return evaluate_case(gt, pred, labels)


def model_rows(model_dir: Path, gt_dir: Path, labels: dict, cache: Path, workers: int):
    folds = sorted(model_dir.glob('fold_*/validation'))
    preds = {p.name: p for d in folds for p in d.glob('*.nii.gz')}
    gts = sorted(gt_dir.glob('*.nii.gz'))
    complete = len(folds) == 5 and all(g.name in preds for g in gts)
    if cache.exists() and cache.stat().st_mtime > max(p.stat().st_mtime for p in preds.values()):
        return pd.read_csv(cache), complete
    jobs = [(g, preds[g.name], labels) for g in gts if g.name in preds]
    with Pool(workers) as pool:
        rows = [r for rs in pool.map(_eval, jobs) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df, complete


def costs(model_dir: Path):
    """Parameters and median time per epoch from the fold-0 checkpoint (nnU-Net models only)."""
    ck = model_dir / 'fold_0' / 'checkpoint_final.pth'
    if not ck.exists():
        return {}
    import torch
    c = torch.load(ck, map_location='cpu', weights_only=False)
    # in nnU-Net state dicts the same tensors appear under several names (decoder.encoder.*, all_modules.*);
    # torch.load preserves storage sharing -> deduplicate by data pointer. Integer buffers are excluded.
    seen, n = set(), 0
    for k, v in c['network_weights'].items():
        if v.is_floating_point() and 'relative_position_index' not in k and v.data_ptr() not in seen:
            seen.add(v.data_ptr()); n += v.numel()
    out = {'params_M': round(n / 1e6, 1)}
    lg = c.get('logging', {})
    if 'epoch_start_timestamps' in lg and 'epoch_end_timestamps' in lg:
        t = np.array(lg['epoch_end_timestamps']) - np.array(lg['epoch_start_timestamps'])
        out['s_per_epoch'] = round(float(np.median(t)), 1)
        out['epochs'] = len(t)
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    ds = os.environ.get('DATASET_NAME', 'Dataset501_KiPA')
    ap = argparse.ArgumentParser()
    res = Path(os.environ.get('nnUNet_results', '.')) / ds
    raw = Path(os.environ.get('nnUNet_raw', '.')) / ds
    ap.add_argument('--results', nargs='+', default=[str(res)],
                    help="one or more results folders (…/Dataset501_KiPA); 'path=tag' appends [tag] to the model "
                         "names, e.g. to merge results trained on another machine")
    ap.add_argument('--gt', type=Path, default=raw / 'labelsTr')
    ap.add_argument('--dataset_json', type=Path, default=raw / 'dataset.json')
    ap.add_argument('--baseline', default='nnUNetTrainerBench__nnUNetPlans')
    ap.add_argument('--out', type=Path, default=Path('results') / 'benchmark')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--include_incomplete', action='store_true', help='also report models without a full 5-fold CV')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    labels = json.loads(a.dataset_json.read_text())['labels']

    all_rows, info = [], []
    model_dirs = []
    for spec in a.results:
        root, _, tag = spec.partition('=')
        root = Path(root)
        if not root.is_dir():
            print(f'[warning] {root} does not exist, skipped'); continue
        model_dirs += [(d, tag) for d in sorted(p for p in root.iterdir() if p.is_dir() and list(p.glob('fold_*/validation')))]
    for d, tag in model_dirs:
        base = d.name.replace('__3d_fullres', '')
        name = base + (f'@{tag}' if tag else '')
        logs = sorted(d.glob('fold_0/training_log_*.txt'))
        bs1 = bool(logs) and 'batch size forced' in logs[0].read_text(errors='ignore')
        LABEL[name] = PRETTY.get(base, base) + (' (batch 1)' if bs1 else '') + (f' [{tag}]' if tag else '')
        df, complete = model_rows(d, a.gt, labels, a.out / f'cases_{name}.csv', a.workers)
        info.append({'model_id': name, 'model': LABEL[name], 'complete_cv': complete,
                     'cases': df['case'].nunique(), **costs(d)})
        if complete or a.include_incomplete:
            df.insert(0, 'model', name)
            all_rows.append(df)
        print(f"{LABEL[name]}: {df['case'].nunique()} cases{'' if complete else ' (INCOMPLETE CV)'}")
    if not all_rows:
        raise SystemExit('No model with a complete 5-fold CV (use --include_incomplete to see partial results).')
    df = pd.concat(all_rows, ignore_index=True)
    df.to_csv(a.out / 'per_case.csv', index=False)
    pd.DataFrame(info).to_csv(a.out / 'models.csv', index=False)

    # ---- summary tables ----
    metrics = [('dice', 'Dice', 3), ('hd95_mm', 'HD95 (mm)', 1), ('cldice', 'clDice', 3),
               ('betti0_err', 'Betti-0 error', 1)]
    lines = []
    for m, mname, nd in metrics:
        cls = CLASSES if m in ('dice', 'hd95_mm') else ['renal_artery', 'renal_vein']
        lines.append(f'\n### {mname}\n')
        if m == 'hd95_mm':
            lines.append('_Missed or hallucinated structure = penalty equal to the image diagonal._\n')
        lines.append('| Model | ' + ' | '.join(NAMES[c] for c in cls) + (' | mean |' if m == 'dice' else ' |'))
        lines.append('|---' * (len(cls) + 1 + (m == 'dice')) + '|')
        for model in df['model'].unique():
            sub = df[df.model == model]
            cells = []
            for c in cls:
                v = sub[sub['class'] == c][m]
                cells.append(f'{v.mean():.{nd}f} ± {v.std():.{nd}f}')
            if m == 'dice':
                cells.append(f"{sub.groupby('case')['dice'].mean().mean():.{nd}f}")
            lines.append(f'| {LABEL[model]} | ' + ' | '.join(cells) + ' |')

    # ---- statistical tests against the baseline ----
    stats = []
    if a.baseline in df['model'].unique():
        base = df[df.model == a.baseline]
        for model in [m for m in df['model'].unique() if m != a.baseline]:
            sub = df[df.model == model]
            for m, cls in [('dice', CLASSES), ('cldice', ['renal_artery', 'renal_vein'])]:
                for c in cls:
                    x = base[base['class'] == c].set_index('case')[m]
                    y = sub[sub['class'] == c].set_index('case')[m]
                    j = x.index.intersection(y.index)
                    x, y = x[j].astype(float), y[j].astype(float)
                    ok = ~(x.isna() | y.isna())
                    x, y = x[ok], y[ok]
                    p = wilcoxon(y, x).pvalue if len(x) > 5 and (y - x).abs().sum() > 0 else np.nan
                    stats.append({'model': LABEL[model], 'metric': m, 'class': NAMES[c],
                                  'mean_delta': float((y - x).mean()), 'p': p, 'n': len(x)})
        st = pd.DataFrame(stats)
        if len(st):
            for m in st['metric'].unique():
                sel = (st.metric == m) & st.p.notna()
                st.loc[sel, 'p_holm'] = holm(st.loc[sel, 'p'])
            st.to_csv(a.out / 'stat_tests.csv', index=False)
            lines.append(f'\n### Differences vs {LABEL.get(a.baseline, a.baseline)} '
                         '(paired Wilcoxon per case, Holm-corrected p)\n')
            lines.append('| Model | metric | class | mean Δ | p (Holm) |')
            lines.append('|---|---|---|---|---|')
            for _, r in st.iterrows():
                star = ' *' if r.get('p_holm', 1) < 0.05 else ''
                lines.append(f"| {r.model} | {r.metric} | {r['class']} | {r.mean_delta:+.3f} | "
                             f"{r.get('p_holm', float('nan')):.3g}{star} |")

    info_df = pd.DataFrame(info)
    lines.append('\n### Models and costs\n')
    lines.append(info_df.to_markdown(index=False) if hasattr(info_df, 'to_markdown') else info_df.to_string())
    (a.out / 'report.md').write_text('# KiPA22 benchmark — 5-fold cross-validation\n' + '\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nFiles in {a.out}: report.md, per_case.csv, stat_tests.csv, models.csv')


if __name__ == '__main__':
    main()
