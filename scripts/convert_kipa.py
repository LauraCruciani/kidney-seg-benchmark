#!/usr/bin/env python3
"""Convert KiPA22 to the nnU-Net v2 raw format.

KiPA22 labels (official definition):
    0 = background, 1 = renal vein, 2 = kidney, 3 = renal artery, 4 = tumor

The script searches --kipa_dir recursively for pairs of "image(s)"/"label(s)" folders containing .nii/.nii.gz
files with the same name. Folders whose path contains "test" become imagesTs/labelsTs, the others imagesTr/labelsTr.

Usage:
    python scripts/convert_kipa.py --kipa_dir /path/to/KiPA22 --out $nnUNet_raw/Dataset501_KiPA [--dry_run]
"""
import argparse
import json
import re
import shutil
from pathlib import Path

LABELS = {"background": 0, "renal_vein": 1, "kidney": 2, "renal_artery": 3, "tumor": 4}
NII = (".nii.gz", ".nii")


def strip_ext(name: str) -> str:
    for e in NII:
        if name.endswith(e):
            return name[: -len(e)]
    return name


def find_pairs(root: Path, exclude=()):
    """Return [(split, case_id, img_path, lbl_path)]."""
    pairs = []
    for img_dir in sorted(p for p in root.rglob("*") if p.is_dir() and p.name.lower() in ("image", "images")):
        rel = str(img_dir.relative_to(root)).lower()
        if any(e.lower() in rel for e in exclude):
            print(f"Excluded: {img_dir}")
            continue
        lbl_dir = next((img_dir.parent / n for n in ("label", "labels", "Label", "Labels")
                        if (img_dir.parent / n).is_dir()), None)
        if lbl_dir is None:
            continue
        split = "Ts" if "test" in str(img_dir.parent.relative_to(root)).lower() else "Tr"
        prefix = re.sub(r"[^A-Za-z0-9]+", "", img_dir.parent.name) or "case"
        labels = {strip_ext(f.name): f for f in lbl_dir.iterdir() if f.name.endswith(NII)}
        for img in sorted(f for f in img_dir.iterdir() if f.name.endswith(NII)):
            stem = strip_ext(img.name)
            if stem not in labels:
                print(f"WARNING: no label for {img}, skipped")
                continue
            case_id = f"KiPA_{prefix}_{re.sub(r'[^A-Za-z0-9]+', '', stem)}"
            pairs.append((split, case_id, img, labels[stem]))
    return pairs


def copy_nii(src: Path, dst: Path):
    """Copy as .nii.gz (compress if needed)."""
    if src.name.endswith(".nii.gz"):
        shutil.copyfile(src, dst)
    else:
        import SimpleITK as sitk
        sitk.WriteImage(sitk.ReadImage(str(src)), str(dst), useCompression=True)


def check_labels(lbl: Path):
    import SimpleITK as sitk
    import numpy as np
    # GetArrayFromImage (copy): a view on a temporary image can segfault
    vals = set(np.unique(sitk.GetArrayFromImage(sitk.ReadImage(str(lbl)))).tolist())
    bad = vals - set(LABELS.values())
    if bad:
        raise ValueError(f"{lbl}: unexpected label values {sorted(bad)}")
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kipa_dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="e.g. $nnUNet_raw/Dataset501_KiPA")
    ap.add_argument("--no_check", action="store_true", help="do not check label values")
    ap.add_argument("--exclude", default="",
                    help="comma-separated path substrings to ignore (e.g. folders with already-resampled copies)")
    ap.add_argument("--dry_run", action="store_true", help="list and check the pairs without copying anything")
    args = ap.parse_args()

    pairs = find_pairs(args.kipa_dir, [e for e in args.exclude.split(",") if e])
    if not pairs:
        raise SystemExit(f"No image/label pairs found under {args.kipa_dir}")
    for s in ("Tr", "Ts") if not args.dry_run else ():
        (args.out / f"images{s}").mkdir(parents=True, exist_ok=True)
        (args.out / f"labels{s}").mkdir(parents=True, exist_ok=True)

    n_tr = 0
    seen = set()
    for split, case_id, img, lbl in pairs:
        if case_id in seen:
            raise SystemExit(f"Duplicate ID {case_id}")
        seen.add(case_id)
        if not args.no_check:
            check_labels(lbl)
        if args.dry_run:
            print(f"{split} {case_id}: {img} + {lbl}")
            n_tr += split == "Tr"
            continue
        copy_nii(img, args.out / f"images{split}" / f"{case_id}_0000.nii.gz")
        copy_nii(lbl, args.out / f"labels{split}" / f"{case_id}.nii.gz")
        n_tr += split == "Tr"

    if args.dry_run:
        print(f"[dry run] {n_tr} training cases, {len(pairs) - n_tr} test cases")
        return
    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": LABELS,
        "numTraining": n_tr,
        "file_ending": ".nii.gz",
        "name": "KiPA22",
        "description": "Kidney Parsing 2022: renal vein, kidney, renal artery, tumor (CTA)",
    }
    (args.out / "dataset.json").write_text(json.dumps(dataset_json, indent=2))
    print(f"Done: {n_tr} training cases, {len(pairs) - n_tr} test cases -> {args.out}")


if __name__ == "__main__":
    main()
