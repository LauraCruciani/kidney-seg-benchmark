#!/usr/bin/env python3
"""Per-class metrics: Dice, HD95 (mm), ASSD (mm) and, for vessels, clDice and Betti-0 error.

clDice (Shit et al., CVPR 2021) measures how well the skeleton of a structure is preserved: it is more sensitive
than Dice to breaks in thin vessels. The Betti-0 error is the difference in the number of connected components.

Usage:
    python scripts/evaluate.py --gt labelsTs --pred pred_dir --dataset_json dataset.json --out metrics.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage
from skimage.morphology import skeletonize

VESSEL_NAMES = ("renal_vein", "renal_artery")


def surface(mask):
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1))


def surface_distances(a, b, spacing):
    """Distances (mm) from the surface of a to the surface of b."""
    sa, sb = surface(a), surface(b)
    dt_b = ndimage.distance_transform_edt(~sb, sampling=spacing)
    return dt_b[sa]


def dice(a, b):
    s = a.sum() + b.sum()
    return 2.0 * (a & b).sum() / s if s else np.nan


def cldice(pred, gt):
    if not pred.any() or not gt.any():
        return np.nan
    sp, sg = skeletonize(pred).astype(bool), skeletonize(gt).astype(bool)
    tprec = (sp & gt).sum() / max(sp.sum(), 1)
    tsens = (sg & pred).sum() / max(sg.sum(), 1)
    return 2 * tprec * tsens / (tprec + tsens) if (tprec + tsens) else 0.0


def evaluate_case(gt_path, pred_path, labels):
    gt_img = sitk.ReadImage(str(gt_path))
    gt = sitk.GetArrayFromImage(gt_img)
    pred = sitk.GetArrayFromImage(sitk.ReadImage(str(pred_path)))
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {gt_path} {gt.shape} vs {pred_path} {pred.shape}")
    spacing = gt_img.GetSpacing()[::-1]  # SimpleITK xyz -> array zyx
    rows = []
    for name, val in labels.items():
        if val == 0:
            continue
        g, p = gt == val, pred == val
        row = {"case": gt_path.name.replace(".nii.gz", ""), "class": name, "dice": dice(p, g),
               "hd95_mm": np.nan, "assd_mm": np.nan, "cldice": np.nan,
               "gt_voxels": int(g.sum()), "pred_voxels": int(p.sum())}
        if g.any() and p.any():
            d1, d2 = surface_distances(p, g, spacing), surface_distances(g, p, spacing)
            row["hd95_mm"] = max(np.percentile(d1, 95), np.percentile(d2, 95))
            row["assd_mm"] = (d1.sum() + d2.sum()) / (len(d1) + len(d2))
        elif g.any() != p.any():
            # missed (or hallucinated) structure: penalty = image diagonal, the usual convention
            # (otherwise NaN drops out of the mean and rewards models that miss the structure)
            diag = float(np.sqrt(sum((n * s) ** 2 for n, s in zip(gt.shape, spacing))))
            row["hd95_mm"] = row["assd_mm"] = diag
            row["missed"] = int(g.any() and not p.any())
        if name in VESSEL_NAMES:
            row["cldice"] = cldice(p, g)
            # Betti-0: number of connected components (26-connectivity); a broken vessel has more
            st = ndimage.generate_binary_structure(3, 3)
            row["cc_gt"] = int(ndimage.label(g, structure=st)[1])
            row["cc_pred"] = int(ndimage.label(p, structure=st)[1])
            row["betti0_err"] = abs(row["cc_pred"] - row["cc_gt"])
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--pred", required=True, type=Path, nargs="+",
                    help="one or more prediction folders (e.g. the 5 fold_*/validation folders)")
    ap.add_argument("--model", default="", help="model name written in the CSV")
    ap.add_argument("--dataset_json", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("metrics.csv"))
    args = ap.parse_args()

    labels = json.loads(args.dataset_json.read_text())["labels"]
    rows = []
    preds = {}
    for d in args.pred:
        for f in d.glob("*.nii.gz"):
            preds[f.name] = f
    missing = 0
    for gt_path in sorted(args.gt.glob("*.nii.gz")):
        if gt_path.name not in preds:
            missing += 1
            continue
        rows.extend(evaluate_case(gt_path, preds[gt_path.name], labels))
    if missing:
        print(f"WARNING: {missing} cases without prediction")
    if not rows:
        raise SystemExit("No case evaluated.")
    df = pd.DataFrame(rows)
    df.insert(0, "model", args.model)
    df.to_csv(args.out, index=False)
    cols = [c for c in ["dice", "hd95_mm", "assd_mm", "cldice", "betti0_err"] if c in df]
    summary = df.groupby("class")[cols].agg(["mean", "std"])
    print(summary.round(3).to_string())
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.csv"))


if __name__ == "__main__":
    main()
