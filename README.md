# Kidney, tumor and renal vessel segmentation on CTA: a controlled benchmark

A reproducible benchmark of 3D segmentation models for **kidney, kidney tumor, renal artery and renal vein** on
contrast-enhanced CT angiography, built on [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) and
[MONAI](https://github.com/Project-MONAI/MONAI), using the public [KiPA22](https://kipa22.grand-challenge.org/)
dataset.

Every model is trained **inside the same pipeline**: same preprocessing, data augmentation, patch sampling, 5-fold
splits and sliding-window inference. Differences in the results can therefore be attributed to the architecture or
the loss, not to the training recipe. The benchmark covers:

- **strong CNN baselines**: nnU-Net and nnU-Net ResEnc (M, L), the current reference point in 3D medical
  segmentation according to *nnU-Net Revisited* (Isensee et al., MICCAI 2024);
- **recent architectures**: MedNeXt (B, M, L) and SwinUNETR-v2;
- **topology-aware losses for thin vessels**: soft-clDice and Skeleton Recall, evaluated with connectivity metrics
  (clDice, Betti-0 error) and not only with Dice;
- **a lightweight residual U-Net** (ResUNet-DS), trained both inside nnU-Net and with a plain MONAI pipeline, to
  separate the effect of the architecture from that of the training framework.

> **Status:** code complete and tested end to end. The full 5-fold benchmark is running; results will be added here.

---

## Contents

- [Task and data](#task-and-data)
- [Models](#models)
- [Evaluation protocol](#evaluation-protocol)
- [Installation](#installation)
- [Quick start on a workstation](#quick-start-on-a-workstation)
- [Running on a SLURM cluster](#running-on-a-slurm-cluster)
- [Compute requirements](#compute-requirements)
- [KiPA22 literature](#kipa22-literature)
- [Repository structure](#repository-structure)
- [References](#references)

---

## Task and data

**KiPA22** (*Kidney Parsing for Renal Cancer Treatment*, MICCAI 2022 challenge): 130 CTA scans with four annotated
structures. 70 cases come with labels and are used here for 5-fold cross-validation; 30 open-test images are released
without labels.

| Label | Structure |
|---|---|
| 0 | background |
| 1 | renal vein |
| 2 | kidney |
| 3 | renal artery |
| 4 | tumor |

The renal artery is a thin, branching structure that occupies a tiny fraction of the volume, which makes it the
hardest class and the one where topology matters most.

The data is **not** included in this repository. Register on the
[challenge website](https://kipa22.grand-challenge.org/) to download it.

## Models

| Trainer (`-tr`) | Plans (`-p`) | Model | Reference |
|---|---|---|---|
| `nnUNetTrainerBench` | `nnUNetPlans` | nnU-Net, plain U-Net | Isensee et al., *Nat. Methods* 2021 |
| `nnUNetTrainerBench` | `nnUNetResEncUNetMPlans` | nnU-Net ResEnc M | Isensee et al., MICCAI 2024 |
| `nnUNetTrainerBench` | `nnUNetResEncUNetLPlans` | nnU-Net ResEnc L | Isensee et al., MICCAI 2024 |
| `nnUNetTrainerBench_MedNeXtB/M/L` | `nnUNetPlans` | MedNeXt, kernel 3 | Roy et al., MICCAI 2023 |
| `nnUNetTrainerBench_SwinUNETR` | `nnUNetPlans` | SwinUNETR-v2 | He et al., MICCAI 2023 |
| `nnUNetTrainerBench_ResUNetDS` | `nnUNetPlans` | Residual 3D U-Net with 4-level deep supervision | — |
| `nnUNetTrainerBench_clDice` | `nnUNetResEncUNetMPlans` | ResEnc M + soft-clDice on vessels | Shit et al., CVPR 2021 |
| `nnUNetTrainerBench_SkelRecall` | `nnUNetResEncUNetMPlans` | ResEnc M + Skeleton Recall on vessels | Kirchhoff et al., ECCV 2024 |
| `scripts/monai_baseline.py` | — | ResUNet-DS with a plain MONAI pipeline | — |

Implementation notes:

- All trainers live in [`trainers/benchmark_trainers.py`](trainers/benchmark_trainers.py) and are picked up by
  nnU-Net through the `nnUNet_extTrainer` environment variable: **nnU-Net itself is not modified**.
- MedNeXt and SwinUNETR use the MONAI implementations and AdamW, as in the original papers. The nnU-Net-style CNNs use
  the nnU-Net recipe (SGD with Nesterov momentum, lr 0.01, polynomial decay).
- SwinUNETR needs patch sizes divisible by 32: the patch is rounded down automatically (160×128×112 → 160×128×96) and
  the change is saved with the model, so inference uses the same patch.
- **soft-clDice** is computed on the artery and vein classes, inside the bounding box of the ground-truth vessels and
  with per-iteration gradient checkpointing of the soft skeleton; without these, it does not fit in 12 GB.
- **Skeleton Recall** computes the ground-truth skeleton on the GPU with the soft (morphological) skeleton instead of
  `skimage` in the data loader as in the original implementation. It should be reported as a variant.
- Training length is controlled by environment variables (`NNUNET_EPOCHS`, `NNUNET_ITERS`, …): see the docstring of
  the trainers file. The benchmark uses **250 epochs × 250 iterations** for every model.

## Evaluation protocol

- **5-fold cross-validation** on the 70 labelled cases, with the **same splits for every model**
  (`splits_final.json`, created by nnU-Net with a fixed seed). Every case is predicted exactly once, by a model that
  never saw it. nnU-Net uses the final checkpoint, so the held-out fold is never used for model selection. The MONAI
  pipeline uses an *inner* validation split, taken from the training cases of each fold, for early stopping and
  checkpoint selection.
- **Single resampling.** Images are resampled once, from the original files: nnU-Net to its median spacing
  (0.633 mm isotropic on KiPA), the MONAI pipeline to 1 mm. Predictions are mapped back to the **original image
  space** before evaluation.
- **Metrics** per case and per class ([`scripts/evaluate.py`](scripts/evaluate.py)):
  - Dice;
  - HD95 and ASSD in mm. A missed or hallucinated structure gets a penalty equal to the image diagonal, so that a
    model is never rewarded for missing a structure (with NaN it would silently drop out of the mean);
  - for the vessels, clDice and the **Betti-0 error**, the absolute difference in the number of connected components
    (26-connectivity) between prediction and ground truth.
- **Statistics:** paired Wilcoxon signed-rank tests per case against a baseline, with Holm correction for multiple
  comparisons ([`scripts/benchmark_report.py`](scripts/benchmark_report.py)).

Two pitfalls that this setup is designed to avoid, both easy to fall into with custom pipelines:

1. **Double resampling.** Resampling an image to a new spacing but saving it with the *original* header, then
   letting the training pipeline resample it again, silently shrinks the anatomy. The network then works at a much
   coarser effective resolution than intended, which is fatal for thin vessels.
2. **Validation leakage.** Using the same held-out cases for early stopping, checkpoint selection *and* the reported
   score gives optimistically biased results. Here, reported scores always come from cases that played no role in
   training or model selection.

## Installation

Python ≥ 3.10 and an NVIDIA GPU. Install PyTorch for your CUDA version first (see [pytorch.org](https://pytorch.org)),
then:

```bash
pip install -r requirements.txt
```

`nnunetv2` is pinned to 2.8.1 and `monai` to 1.6.2 (which requires `torch >= 2.8`; nnU-Net 2.8.1 excludes
`torch 2.9.*`). A Singularity/Apptainer recipe is provided in [`container/nnunet.def`](container/nnunet.def).

## Quick start on a workstation

```bash
# 0. Environment (edit DATA_DIR and the Python environment line in env.sh)
source env.sh

# 1. Convert KiPA22 to the nnU-Net raw format (use --dry_run first to check what is found)
python scripts/convert_kipa.py --kipa_dir /path/to/KiPA22 --out $nnUNet_raw/$DATASET_NAME

# 2. Fingerprint, plans and preprocessing. The three plans share the same preprocessed data.
nnUNetv2_extract_fingerprint -d $DATASET_ID --verify_dataset_integrity
for PL in ExperimentPlanner nnUNetPlannerResEncM nnUNetPlannerResEncL; do
  nnUNetv2_plan_experiment -d $DATASET_ID -pl $PL
done
nnUNetv2_preprocess -d $DATASET_ID -plans_name nnUNetPlans -c 3d_fullres

# 3. Smoke test: every trainer for 2 tiny epochs on fold 0 (~20 min). Checks that everything runs.
bash scripts/smoke_test.sh

# 4. The benchmark. It can be stopped and restarted at any time: it resumes from the last checkpoint.
setsid nohup bash scripts/run_benchmark.sh > logs/bench/queue.log 2>&1 < /dev/null &
tail -f logs/bench/queue.log

# 5. Report: tables, statistical tests, costs -> results/benchmark/report.md
python scripts/benchmark_report.py
```

The 5-fold splits are created by nnU-Net at the first training, so run at least one nnU-Net model before the MONAI
pipeline (the default queue does).

Useful extras:

- `python scripts/probe_models.py` measures parameters, peak GPU memory and seconds per iteration of every trainer,
  to check what fits on your GPU before starting.
- Models that do not fit at batch 2 can run at batch 1 with twice the iterations per epoch, so that they see the same
  number of patches: `bash scripts/run_benchmark.sh nnUNetTrainerBench_MedNeXtB:nnUNetPlans@1:500`. This is a
  deviation from the recipe: the report marks such models with *(batch 1)*.

## Running on a SLURM cluster

Everything runs inside the Singularity/Apptainer container. The cluster-specific settings are in
[`slurm/config.sh`](slurm/config.sh) (data folder, optional environment module) and in `SBATCH_ARGS` (partition,
QOS, GPU type, time limit).

```bash
# 1. Copy the repository and the converted + preprocessed data (nnUNet_raw and nnUNet_preprocessed) to the cluster,
#    under DATA_DIR. Copying splits_final.json too guarantees identical folds across machines.

# 2. Build the container once (~20-30 min)
sbatch slurm/build_container.sbatch

# 3. Short test, then the real queue, inside screen/tmux on the login node
NNUNET_EPOCHS=2 NNUNET_ITERS=5 FOLDS=0 bash scripts/slurm_queue.sh nnUNetTrainerBench:nnUNetPlans
bash scripts/slurm_queue.sh small                     # models that fit in ~20 GB
SBATCH_ARGS="--gres=gpu:a100:1 --time=72:00:00" bash scripts/slurm_queue.sh large   # >= 40 GB GPU

# 4. Copy the results back and merge them with local ones in a single report
python scripts/benchmark_report.py --results $nnUNet_results/$DATASET_NAME /path/to/cluster_results/$DATASET_NAME=cluster
```

The queue submits one job at a time and resubmits it after the time limit until the fold is complete: the benchmark
trainers save a checkpoint every 10 epochs. If your preprocessing must run on the cluster, use
`sbatch slurm/preprocess.sbatch`.

## Compute requirements

Measured on a 12 GB laptop GPU (RTX 5070 Ti Laptop), mixed precision, nnU-Net patch 160×128×112, `cudnn.benchmark`
on (as in `nnUNetv2_train`). Times per fold are estimates for 250 epochs × 250 iterations.

| Model | Params | Batch | Peak GPU memory | s / iteration | ≈ time per fold |
|---|---|---|---|---|---|
| nnU-Net (U-Net) | 30.8 M | 2 | 9.6 GB | 0.43 | 8 h |
| nnU-Net ResEnc M | 101.9 M | 2 | 10.9 GB | 0.60 | 10.5 h |
| ResEnc M + Skeleton Recall | 101.9 M | 2 | 10.9 GB | 0.69 | 12 h |
| ResEnc M + clDice | 101.9 M | 2 | < 12 GB | ≈ 0.93 | 16 h |
| ResUNet-DS (nnU-Net) | 20.0 M | 2 | 11.3 GB | 0.55 | 9.5 h |
| ResUNet-DS (MONAI, 96³, 150 epochs) | 20.0 M | 2 × 1 | — | — | 1–2 h |
| SwinUNETR-v2 | 72.8 M | 1 (×500 it) | 8.0 GB | 0.72 | 25 h |
| MedNeXt-B | 10.5 M | 1 (×500 it) | 11.7 GB | 0.56 | 19.5 h |
| MedNeXt-M / L, ResEnc L | | 2–3 | > 24 GB | | ≥ 40 GB GPU |

At batch 2, SwinUNETR needs about 13 GB and MedNeXt-B about 21 GB.

## KiPA22 literature

For context, Dice scores (%) self-reported by challenge participants. They use different protocols (validation
split, open test set, cross-validation), so they are **not directly comparable** with each other or with the 5-fold
cross-validation used here, but they give the order of magnitude: about 95–96 on the kidney and 85–89 on tumor and
vessels.

| Work | Method | Kidney | Tumor | Artery | Vein | Evaluated on |
|---|---|---|---|---|---|---|
| Ye et al., arXiv:2208.05772 | nnU-Net + contour regularization | 95.6 | 88.8 | 87.3 | 84.9 | validation |
| Bu et al., arXiv:2208.05241 | CANet (4th place) | 95.8 | 89.1 | 87.5 | 84.9 | as reported |
| Wang et al., arXiv:2209.02247 | U-Net variants | mean ≈ 89.0 | | | | open test (30 cases) |
| Boundary-Aware Network, LNCS doi:10.1007/978-3-031-27324-7_2 | BA-Net | mean 89.65 | | | | 4-fold CV |

## Repository structure

```
trainers/benchmark_trainers.py  all benchmark trainers (architectures and topology-aware losses)
scripts/convert_kipa.py         KiPA22 -> nnU-Net raw format
scripts/monai_baseline.py       ResUNet-DS with a plain MONAI pipeline, same folds, predictions in original space
scripts/evaluate.py             per-case metrics: Dice, HD95, ASSD, clDice, Betti-0 error
scripts/benchmark_report.py     tables, paired statistical tests, parameters and timing -> report.md
scripts/probe_models.py         parameters, peak memory and speed of every trainer on your GPU
scripts/smoke_test.sh           2-epoch end-to-end test of every trainer
scripts/run_benchmark.sh        resumable 5-fold queue on a single workstation GPU
scripts/slurm_queue.sh          resumable 5-fold queue on a SLURM cluster (login node, one job at a time)
slurm/                          sbatch scripts (build, preprocess, train, MONAI baseline, predict) + config.sh
container/nnunet.def            Singularity/Apptainer recipe (PyTorch 2.8, nnU-Net 2.8.1, MONAI 1.6.2)
env.sh                          environment variables for workstation runs
```

## References

**Architectures**
- Isensee F., Jaeger P.F., Kohl S.A.A., Petersen J., Maier-Hein K.H. *nnU-Net: a self-configuring method for deep
  learning-based biomedical image segmentation.* Nature Methods 18:203–211, 2021.
- Isensee F., Wald T., Ulrich C., Baumgartner M., Roy S., Maier-Hein K., Jaeger P.F. *nnU-Net Revisited: A Call for
  Rigorous Validation in 3D Medical Image Segmentation.* MICCAI 2024. arXiv:2404.09556.
- Roy S., Koehler G., Ulrich C., Baumgartner M., Petersen J., Isensee F., Jaeger P.F., Maier-Hein K. *MedNeXt:
  Transformer-driven Scaling of ConvNets for Medical Image Segmentation.* MICCAI 2023. arXiv:2303.09975.
- Hatamizadeh A., Nath V., Tang Y., Yang D., Roth H., Xu D. *Swin UNETR: Swin Transformers for Semantic Segmentation
  of Brain Tumors in MRI Images.* BrainLes @ MICCAI 2021. arXiv:2201.01266.
- He Y., Nath V., Yang D., Tang Y., Myronenko A., Xu D. *SwinUNETR-V2: Stronger Swin Transformers with Stagewise
  Convolutions for 3D Medical Image Segmentation.* MICCAI 2023. doi:10.1007/978-3-031-43901-8_40.
- Milletari F., Navab N., Ahmadi S.-A. *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image
  Segmentation.* 3DV 2016. (residual blocks with PReLU and strided-convolution downsampling, as in ResUNet-DS)

**Topology-aware losses**
- Shit S., Paetzold J.C., et al. *clDice – a Novel Topology-Preserving Loss Function for Tubular Structure
  Segmentation.* CVPR 2021.
- Kirchhoff Y., Rokuss M.R., Roy S., et al. *Skeleton Recall Loss for Connectivity Conserving and Resource Efficient
  Segmentation of Thin Tubular Structures.* ECCV 2024.

**Dataset**
- KiPA22 challenge: https://kipa22.grand-challenge.org/ — challenge design document:
  https://zenodo.org/records/6361938
- He Y., et al. *Dense biased networks with deep priori anatomy and hard region adaptation: Semi-supervised learning
  for fine renal artery segmentation.* Medical Image Analysis, 2020.
- He Y., et al. *Meta grayscale adaptive network for 3D integrated renal structures segmentation.* Medical Image
  Analysis, 2021.

**Statistics**
- Wilcoxon F. *Individual comparisons by ranking methods.* Biometrics Bulletin, 1945.
- Holm S. *A simple sequentially rejective multiple test procedure.* Scandinavian Journal of Statistics, 1979.

## License

[MIT](LICENSE). The KiPA22 data is subject to the challenge's own terms and is not redistributed here.
