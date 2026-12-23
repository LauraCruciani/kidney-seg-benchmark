"""nnU-Net v2 trainers for the KiPA22 benchmark (kidney, tumor, renal artery, renal vein).

All models share the same nnU-Net pipeline (preprocessing, data augmentation, patch sampling, 5-fold splits,
sliding-window inference). Only what the trainer name says is changed.

Training length is set with environment variables:
  NNUNET_EPOCHS      number of epochs (default 1000, as in nnU-Net)
  NNUNET_ITERS       training iterations per epoch (default 250)
  NNUNET_VAL_ITERS   validation iterations per epoch (default 50)
  NNUNET_SAVE_EVERY  save checkpoint_latest every N epochs (default 10; nnU-Net uses 50)
  NNUNET_BATCH_SIZE  override the plans batch size (for small GPUs; double NNUNET_ITERS to keep samples seen equal)

Available trainers (use with -tr NAME):
  Architectures (with -p nnUNetPlans, i.e. same patch/batch as the nnU-Net U-Net):
    nnUNetTrainerBench             architecture from the plans: nnU-Net U-Net (nnUNetPlans) or ResEnc (nnUNetResEnc*Plans)
    nnUNetTrainerBench_ResUNetDS   residual 3D U-Net with 4-output deep supervision (lightweight baseline)
    nnUNetTrainerBench_MedNeXtB    MedNeXt-B, kernel 3 (Roy et al., MICCAI 2023), MONAI implementation
    nnUNetTrainerBench_MedNeXtM    MedNeXt-M, kernel 3
    nnUNetTrainerBench_MedNeXtL    MedNeXt-L, kernel 3 (needs >= 24 GB GPU)
    nnUNetTrainerBench_SwinUNETR   SwinUNETR-v2 (He et al., MICCAI 2023), MONAI implementation
  Topology-aware losses for vessels (architecture from the plans, e.g. -p nnUNetResEncUNetMPlans):
    nnUNetTrainerBench_clDice      + soft-clDice (Shit et al., CVPR 2021) on artery and vein
    nnUNetTrainerBench_SkelRecall  + Skeleton Recall (Kirchhoff et al., ECCV 2024), GPU variant
"""
import os
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch._dynamo import OptimizedModule

from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

# KiPA22 labels (dataset.json): 1 renal vein, 2 kidney, 3 renal artery, 4 tumor
VESSEL_LABELS = (1, 3)


# --------------------------------------------------------------------------------------------------------------
# Base benchmark trainer
# --------------------------------------------------------------------------------------------------------------
class nnUNetTrainerBench(nnUNetTrainer):
    """Standard nnU-Net with configurable length. The architecture comes from the plans."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get('NNUNET_EPOCHS', 1000))
        self.num_iterations_per_epoch = int(os.environ.get('NNUNET_ITERS', 250))
        self.num_val_iterations_per_epoch = int(os.environ.get('NNUNET_VAL_ITERS', 50))
        # frequent checkpoints: on clusters with time limits jobs get killed and resumed with --c
        self.save_every = int(os.environ.get('NNUNET_SAVE_EVERY', 10))
        # For small GPUs only: this changes the recipe and must be reported with the results
        if os.environ.get('NNUNET_BATCH_SIZE'):
            self.configuration_manager.configuration['batch_size'] = int(os.environ['NNUNET_BATCH_SIZE'])
            self.print_to_log_file(f"WARNING: batch size forced to {os.environ['NNUNET_BATCH_SIZE']}, "
                                   f"{self.num_iterations_per_epoch} iterations/epoch")


def _unwrap(module: nn.Module) -> nn.Module:
    if isinstance(module, nn.parallel.DistributedDataParallel):
        module = module.module
    if isinstance(module, OptimizedModule):
        module = module._orig_mod
    return module


class _CustomArchTrainer(nnUNetTrainerBench):
    """Base class for non-nnU-Net architectures.

    ds_scales: scale factors of the deep-supervision outputs, finest (1.0) to coarsest; None = no deep supervision.
    ds_weights: output weights (None = nnU-Net convention: 1, 1/2, 1/4, ... with the last one at 0).
    optimizer_name: 'sgd' (nnU-Net recipe) or 'adamw' (as in the MedNeXt / SwinUNETR papers).
    """
    ds_scales: Optional[Sequence[float]] = None
    ds_weights: Optional[Sequence[float]] = None
    optimizer_name: str = 'sgd'
    adamw_lr: float = 1e-3
    adamw_weight_decay: float = 1e-4
    required_divisor: int = 16  # patch size must be divisible by this value

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.enable_deep_supervision = self.ds_scales is not None
        patch = list(self.configuration_manager.patch_size)
        k = self.required_divisor
        if any(p % k for p in patch):
            # round down to the multiple the architecture needs, both in the active configuration and in the plans
            # saved with the model (so inference uses the same patch)
            new = [max(k, (p // k) * k) for p in patch]
            self.configuration_manager.configuration['patch_size'] = new
            self.plans_manager.plans['configurations'][configuration]['patch_size'] = new
            self.print_to_log_file(f'Patch {patch} -> {new} (must be divisible by {k})')
        if self.optimizer_name == 'adamw':
            self.initial_lr = self.adamw_lr
            self.weight_decay = self.adamw_weight_decay

    def _get_deep_supervision_scales(self):
        if not self.enable_deep_supervision:
            return None
        nd = len(self.configuration_manager.patch_size)
        return [[float(s)] * nd for s in self.ds_scales]

    def _build_loss(self):
        loss = super()._build_loss()
        if self.enable_deep_supervision and self.ds_weights is not None:
            w = np.asarray(self.ds_weights, dtype=float)
            loss.weight_factors = tuple(w / w.sum())
        return loss

    def set_deep_supervision_enabled(self, enabled: bool):
        mod = _unwrap(self.network)
        if hasattr(mod, 'deep_supervision'):
            mod.deep_supervision = enabled

    def configure_optimizers(self):
        if self.optimizer_name == 'adamw':
            optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.initial_lr,
                                          weight_decay=self.weight_decay, eps=1e-5)
            return optimizer, PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return super().configure_optimizers()


# --------------------------------------------------------------------------------------------------------------
# ResUNet-DS: residual 3D U-Net (V-Net style blocks: PReLU, InstanceNorm, strided-conv downsampling)
# with 4-output deep supervision
# --------------------------------------------------------------------------------------------------------------
def _norm3d(c):
    return nn.InstanceNorm3d(c, affine=True, track_running_stats=False)


class _ResidualBlock3D(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=1, bias=False)
        self.norm1 = _norm3d(cout)
        self.prelu1 = nn.PReLU(cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = _norm3d(cout)
        self.shortcut = nn.Conv3d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.prelu2 = nn.PReLU(cout)

    def forward(self, x):
        out = self.prelu1(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.prelu2(out + self.shortcut(x))


class _Downsample3D(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, 3, stride=2, padding=1, bias=False)
        self.norm = _norm3d(cout)
        self.prelu = nn.PReLU(cout)

    def forward(self, x):
        return self.prelu(self.norm(self.conv(x)))


class _DecoderBlock3D(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.up = nn.ConvTranspose3d(cin, cout, kernel_size=2, stride=2)
        self.residual = _ResidualBlock3D(cout + cskip, cout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        return self.residual(torch.cat([x, skip], dim=1))


class ResUNetDS(nn.Module):
    """Residual 3D U-Net (30-60-120-240-320 channels), 4 outputs at resolution 1, 1/2, 1/4, 1/8."""

    def __init__(self, in_channels=1, num_classes=5, deep_supervision=True):
        super().__init__()
        self.deep_supervision = deep_supervision
        ch = (30, 60, 120, 240, 320)
        self.initial = nn.Conv3d(in_channels, ch[0], 3, padding=1, bias=False)
        self.blocks = nn.ModuleList([_ResidualBlock3D(c, c) for c in ch])
        self.downs = nn.ModuleList([_Downsample3D(ch[i], ch[i + 1]) for i in range(4)])
        self.decs = nn.ModuleList([_DecoderBlock3D(ch[i + 1], ch[i], ch[i]) for i in reversed(range(4))])
        self.outs = nn.ModuleList([nn.Conv3d(ch[i], num_classes, 1) for i in reversed(range(4))])

    def forward(self, x):
        x = self.initial(x)
        skips = []
        for i in range(5):
            x = self.blocks[i](x)
            if i < 4:
                skips.append(x)
                x = self.downs[i](x)
        outs = []
        for dec, out, skip in zip(self.decs, self.outs, reversed(skips)):
            x = dec(x, skip)
            outs.append(out(x))
        outs = outs[::-1]  # finest to coarsest
        return outs if self.deep_supervision else outs[0]


class nnUNetTrainerBench_ResUNetDS(_CustomArchTrainer):
    ds_scales = (1.0, 0.5, 0.25, 0.125)
    ds_weights = (1.0, 0.5, 0.25, 0.125)
    optimizer_name = 'sgd'

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        return ResUNetDS(num_input_channels, num_output_channels, deep_supervision=enable_deep_supervision)


# --------------------------------------------------------------------------------------------------------------
# MedNeXt (MONAI)
# --------------------------------------------------------------------------------------------------------------
class _MedNeXtWrapper(nn.Module):
    """MONAI MedNeXt returns the deep-supervision outputs only in training mode, while nnU-Net also needs them in
    the validation steps during training. The deep_supervision flag controls them explicitly."""

    def __init__(self, net: nn.Module, deep_supervision: bool):
        super().__init__()
        self.net = net
        self.deep_supervision = deep_supervision

    def forward(self, x):
        if not self.deep_supervision:
            self.net.do_ds = False
            try:
                return self.net(x)
            finally:
                self.net.do_ds = True
        was_training = self.net.training
        self.net.training = True  # root module only: the inner GroupNorms do not depend on the mode
        try:
            out = self.net(x)
        finally:
            self.net.training = was_training
        return list(out)


def _mednext(variant: str, cin: int, cout: int, ds: bool) -> nn.Module:
    from monai.networks.nets.mednext import create_mednext
    net = create_mednext(variant, spatial_dims=3, in_channels=cin, out_channels=cout, kernel_size=3,
                         deep_supervision=True)
    return _MedNeXtWrapper(net, ds)


class _MedNeXtTrainer(_CustomArchTrainer):
    variant = 'B'
    ds_scales = (1.0, 0.5, 0.25, 0.125, 0.0625)
    optimizer_name = 'adamw'
    adamw_lr = 1e-3
    adamw_weight_decay = 1e-4


class nnUNetTrainerBench_MedNeXtB(_MedNeXtTrainer):
    variant = 'B'

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        return _mednext('B', num_input_channels, num_output_channels, enable_deep_supervision)


class nnUNetTrainerBench_MedNeXtM(_MedNeXtTrainer):
    variant = 'M'

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        return _mednext('M', num_input_channels, num_output_channels, enable_deep_supervision)


class nnUNetTrainerBench_MedNeXtL(_MedNeXtTrainer):
    variant = 'L'

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        return _mednext('L', num_input_channels, num_output_channels, enable_deep_supervision)


# --------------------------------------------------------------------------------------------------------------
# SwinUNETR-v2 (MONAI)
# --------------------------------------------------------------------------------------------------------------
class nnUNetTrainerBench_SwinUNETR(_CustomArchTrainer):
    ds_scales = None
    optimizer_name = 'adamw'
    adamw_lr = 3e-4
    adamw_weight_decay = 1e-5
    required_divisor = 32

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        from monai.networks.nets import SwinUNETR
        return SwinUNETR(in_channels=num_input_channels, out_channels=num_output_channels, feature_size=48,
                         use_v2=True, use_checkpoint=True, spatial_dims=3)


# --------------------------------------------------------------------------------------------------------------
# Topology-aware losses for vessels
# --------------------------------------------------------------------------------------------------------------
def _soft_erode(x):
    p1 = -F.max_pool3d(-x, (3, 1, 1), 1, (1, 0, 0))
    p2 = -F.max_pool3d(-x, (1, 3, 1), 1, (0, 1, 0))
    p3 = -F.max_pool3d(-x, (1, 1, 3), 1, (0, 0, 1))
    return torch.min(torch.min(p1, p2), p3)


def _soft_dilate(x):
    return F.max_pool3d(x, 3, 1, 1)


def _skel_step(x, skel):
    x = _soft_erode(x)
    img1 = _soft_dilate(_soft_erode(x))
    delta = F.relu(x - img1)
    return x, skel + F.relu(delta - skel * delta)


def soft_skeleton(x: torch.Tensor, iters: int = 10, checkpoint_steps: bool = False) -> torch.Tensor:
    """Differentiable morphological skeleton (Shit et al., CVPR 2021). x: (B, C, X, Y, Z) in [0, 1].
    checkpoint_steps: recompute each iteration in the backward pass (~2 tensors per iteration instead of ~15)."""
    img1 = _soft_dilate(_soft_erode(x))
    skel = F.relu(x - img1)
    for _ in range(iters):
        if checkpoint_steps and x.requires_grad:
            x, skel = torch.utils.checkpoint.checkpoint(_skel_step, x, skel, use_reentrant=False)
        else:
            x, skel = _skel_step(x, skel)
    return skel


class _TopoLoss(nn.Module):
    """nnU-Net loss + topological term on the vessel classes (full-resolution output only)."""

    def __init__(self, base: nn.Module, mode: str, weight: float, classes: Sequence[int], iters: int = 10):
        super().__init__()
        self.base, self.mode, self.weight, self.classes, self.iters = base, mode, weight, tuple(classes), iters

    def forward(self, output, target):
        loss = self.base(output, target)
        out0 = output[0] if isinstance(output, (list, tuple)) else output
        tgt0 = target[0] if isinstance(target, (list, tuple)) else target
        gt = torch.cat([(tgt0 == c) for c in self.classes], dim=1)
        any_vessel = gt.flatten(2).any(-1).any(0).any()
        if not any_vessel:  # patch without vessels: no topological term (Dice+CE handle false positives)
            return loss
        # The term is computed only inside the bounding box of the GT vessels (+ margin): outside it the GT
        # skeleton is zero, and the soft-skeleton memory (gradients of 10 pooling iterations) drops a lot.
        sp = gt.amax(dim=(0, 1))
        m = self.iters + 2
        sl = []
        for ax in range(sp.ndim):
            idx = torch.nonzero(sp.amax(dim=tuple(d for d in range(sp.ndim) if d != ax))).flatten()
            sl.append(slice(max(0, int(idx[0]) - m), int(idx[-1]) + 1 + m))
        sl = (slice(None), slice(None), *sl)
        probs = torch.softmax(out0[sl].float(), dim=1)[:, list(self.classes)]
        gt = gt[sl].float()
        dims = (0, 2, 3, 4)  # batch + space: one value per class
        eps = 1e-6
        with torch.no_grad():
            skel_gt = soft_skeleton(gt, self.iters)
        if self.mode == 'cldice':
            skel_pred = soft_skeleton(probs, self.iters, checkpoint_steps=True)
            tprec = ((skel_pred * gt).sum(dims) + eps) / (skel_pred.sum(dims) + eps)
            tsens = ((skel_gt * probs).sum(dims) + eps) / (skel_gt.sum(dims) + eps)
            topo = 1 - (2 * tprec * tsens / (tprec + tsens)).mean()
        else:  # skeleton recall: dilated ("tubed") GT skeleton, recall of the probabilities on it
            tube = (_soft_dilate(skel_gt) > 0.5).float()
            present = tube.sum(dims) > 0
            recall = ((tube * probs).sum(dims) + eps) / (tube.sum(dims) + eps)
            topo = (1 - recall[present]).mean() if present.any() else probs.sum() * 0
        return loss + self.weight * topo


class nnUNetTrainerBench_clDice(nnUNetTrainerBench):
    topo_weight = 0.5

    def _build_loss(self):
        return _TopoLoss(super()._build_loss(), 'cldice', self.topo_weight, VESSEL_LABELS)


class nnUNetTrainerBench_SkelRecall(nnUNetTrainerBench):
    topo_weight = 1.0

    def _build_loss(self):
        return _TopoLoss(super()._build_loss(), 'skelrecall', self.topo_weight, VESSEL_LABELS)
