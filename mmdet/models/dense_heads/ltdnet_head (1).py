# Copyright (c) 2025. LTDNet Optimized Detection Head.
# Implements 4 optimization strategies from the research proposal:
#   Strategy 1: GhostConv operator replacement in cls branch
#   Strategy 2: Asymmetric decoupled head (cls=lightweight, reg=DCN)
#   Strategy 3: Structural re-parameterization (train multi-branch, inference fused)
#   Strategy 4: Knowledge distillation (optional, compensates accuracy loss)

import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from mmcv.cnn import ConvModule, Scale
from mmcv.runner import force_fp32

from mmdet.core import multi_apply, reduce_mean
from ..builder import HEADS, build_loss
from .anchor_free_head import AnchorFreeHead

INF = 1e8


# =============================================================================
# Strategy 1: GhostConv Module
# Generates feature maps cheaply via linear operations (cheap ops).
# Replaces standard Conv in the classification branch to cut FLOPs.
# =============================================================================
class GhostModule(nn.Module):
    """GhostNet-style module: primary conv + cheap linear ops.

    Instead of using a full Conv2d with C_out filters, we produce half the
    output channels with a normal conv and the other half via cheap 
    depthwise convolutions. This halves the FLOPs roughly.

    Args:
        in_channels (int): Input channels.
        out_channels (int): Output channels.
        kernel_size (int): Primary conv kernel size. Default: 1.
        dw_kernel_size (int): Cheap depthwise kernel size. Default: 3.
        stride (int): Stride. Default: 1.
        relu (bool): Use ReLU. Default: True.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=1,
                 dw_kernel_size=3,
                 stride=1,
                 relu=True):
        super().__init__()
        self.out_channels = out_channels
        init_channels = (out_channels + 1) // 2  # ceil(out/2)
        cheap_channels = out_channels - init_channels

        # Primary conv: produces init_channels feature maps
        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_channels, init_channels, kernel_size,
                      stride=stride, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True) if relu else nn.Identity()
        )

        # Cheap depthwise conv: generates cheap_channels from init_channels
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, cheap_channels, dw_kernel_size,
                      stride=1, padding=dw_kernel_size // 2,
                      groups=init_channels, bias=False),
            nn.BatchNorm2d(cheap_channels),
            nn.ReLU(inplace=True) if relu else nn.Identity()
        )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, :self.out_channels, :, :]  # trim to exact out_channels


class GhostConvModule(nn.Module):
    """GhostConv wrapped as a drop-in replacement for ConvModule.
    
    Preserves the same interface (in_channels, out_channels, kernel_size, ...)
    but uses GhostModule internally for FLOPs reduction.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 padding=1,
                 bias=False,
                 norm_cfg=None,
                 act_cfg=dict(type='ReLU')):
        super().__init__()
        self.ghost = GhostModule(
            in_channels, out_channels,
            kernel_size=1,          # primary: pointwise
            dw_kernel_size=kernel_size,  # cheap: full kernel dw
            stride=stride,
            relu=(act_cfg is not None)
        )

    def forward(self, x):
        return self.ghost(x)


# =============================================================================
# Strategy 3: Re-Parameterizable Conv Block
# At training time: multi-branch (3x3 conv + 1x1 conv + identity).
# At inference time: equivalent single 3x3 conv via structural re-param.
# =============================================================================
class RepConvBlock(nn.Module):
    """Re-parameterizable convolutional block for the regression branch.

    During training, uses a multi-branch topology (3×3, 1×1, identity) for
    strong feature fitting. During inference, these are folded into a single
    equivalent 3×3 convolution for efficiency.

    Args:
        channels (int): Number of input/output channels (must be equal).
        deploy (bool): If True, use the fused single-conv (inference mode).
                       Default: False (training mode).
    """

    def __init__(self, channels, deploy=False):
        super().__init__()
        self.deploy = deploy
        self.channels = channels

        if deploy:
            # Inference: single fused 3×3 conv
            self.reparam_conv = nn.Conv2d(
                channels, channels, 3, padding=1, bias=True)
        else:
            # Training: 3-branch topology
            self.conv3x3 = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels)
            )
            self.conv1x1 = nn.Sequential(
                nn.Conv2d(channels, channels, 1, padding=0, bias=False),
                nn.BatchNorm2d(channels)
            )
            # Identity branch (only when in_channels == out_channels)
            self.identity = nn.BatchNorm2d(channels)

        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.deploy:
            return self.act(self.reparam_conv(x))

        # Multi-branch forward (training)
        out = self.conv3x3(x) + self.conv1x1(x) + self.identity(x)
        return self.act(out)

    def switch_to_deploy(self):
        """Fuse all branches into a single 3×3 conv and switch to deploy mode.
        
        This is called once after training before exporting / running inference.
        """
        if self.deploy:
            return  # already fused

        # Extract equivalent 3×3 kernel + bias for each branch, then sum them
        kernel, bias = self._get_equivalent_kernel_bias()

        self.reparam_conv = nn.Conv2d(
            self.channels, self.channels, 3, padding=1, bias=True)
        self.reparam_conv.weight.data = kernel
        self.reparam_conv.bias.data = bias

        # Remove training branches to free memory
        for attr in ['conv3x3', 'conv1x1', 'identity']:
            if hasattr(self, attr):
                delattr(self, attr)

        self.deploy = True

    def _pad_1x1_to_3x3(self, kernel, bias):
        """Zero-pad a 1×1 kernel to 3×3."""
        return F.pad(kernel, [1, 1, 1, 1]), bias

    def _fuse_bn(self, conv, bn):
        """Absorb BatchNorm into conv: returns (kernel, bias)."""
        kernel = conv.weight
        running_mean = bn.running_mean
        running_var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def _identity_to_3x3(self):
        """Convert BatchNorm identity branch to an equivalent 3×3 conv."""
        input_dim = self.channels
        # Build identity kernel (eye for each channel)
        kernel_value = torch.zeros(
            (self.channels, input_dim, 3, 3),
            dtype=self.conv3x3[0].weight.dtype,
            device=self.conv3x3[0].weight.device)
        for i in range(input_dim):
            kernel_value[i, i % input_dim, 1, 1] = 1
        return self._fuse_bn(
            _FakeConv(kernel_value), self.identity)

    def _get_equivalent_kernel_bias(self):
        """Sum kernels from all branches after BN fusion."""
        k3, b3 = self._fuse_bn(self.conv3x3[0], self.conv3x3[1])
        k1, b1 = self._fuse_bn(self.conv1x1[0], self.conv1x1[1])
        k1, b1 = self._pad_1x1_to_3x3(k1, b1)
        ki, bi = self._identity_to_3x3()
        return k3 + k1 + ki, b3 + b1 + bi


class _FakeConv:
    """Helper to reuse _fuse_bn for a plain weight tensor."""
    def __init__(self, weight):
        self.weight = weight


# =============================================================================
# Strategy 4: Knowledge Distillation Loss
# Feature-level distillation: align student intermediate features with teacher.
# No extra inference cost — only used during training.
# =============================================================================
class FeatureDistillationLoss(nn.Module):
    """Feature-map distillation loss (MSE on aligned features).

    The student's feature maps are adapted (via a 1x1 conv adapter) to match
    the channel dimension of the teacher, then supervised by MSE loss.

    Args:
        student_channels (int): Channel count of student features.
        teacher_channels (int): Channel count of teacher features.
        loss_weight (float): Weight of distillation loss. Default: 0.5.
    """

    def __init__(self, student_channels, teacher_channels, loss_weight=0.5):
        super().__init__()
        self.loss_weight = loss_weight
        # Adapter to align student -> teacher channel dimension
        if student_channels != teacher_channels:
            self.adapter = nn.Conv2d(
                student_channels, teacher_channels, 1, bias=False)
        else:
            self.adapter = nn.Identity()

    def forward(self, student_feat, teacher_feat):
        """
        Args:
            student_feat (Tensor): Student feature map, shape (N, C_s, H, W).
            teacher_feat (Tensor): Teacher feature map, shape (N, C_t, H, W).

        Returns:
            Tensor: Scalar distillation loss.
        """
        student_feat = self.adapter(student_feat)
        # Detach teacher — we don't back-prop into teacher
        loss = F.mse_loss(student_feat, teacher_feat.detach())
        return loss * self.loss_weight


# =============================================================================
# Main: LTDNetHead — Optimized Detection Head
# =============================================================================
@HEADS.register_module()
class LTDNetHead(AnchorFreeHead):
    """Optimized detection head for LTDNet with 4 improvement strategies.

    Based on FCOSHead, with the following improvements applied to the
    detection head (without restructuring the backbone or neck):

    1. **GhostConv in cls branch**: Replaces standard 3×3 convs in the
       classification tower with GhostConv to reduce FLOPs while preserving
       feature expressiveness.

    2. **Asymmetric decoupled head**: Classification branch uses lightweight
       GhostConv. Regression branch retains full standard convs + DCN on
       last layer (spatial precision is critical for small objects).

    3. **Structural Re-Parameterization in reg branch**: During training,
       the regression convs use RepConvBlock (3×3 + 1×1 + identity multi-
       branch). After training, call `switch_to_deploy()` to fuse all
       branches into a single 3×3 conv for faster inference.

    4. **Knowledge Distillation** (optional): Attach a FeatureDistillationLoss
       and call `compute_distill_loss(student_feats, teacher_feats)` during
       training to compensate accuracy drop from lightweighting.

    Args:
        num_classes (int): Number of foreground classes.
        in_channels (int): Input channel count from FPN.
        use_ghost_cls (bool): Enable GhostConv in cls branch. Default: True.
        use_repconv_reg (bool): Enable RepConv in reg branch. Default: True.
        deploy (bool): Deploy (inference) mode — reparam branches fused.
                       Default: False (training).
        distill_loss_weight (float): Weight for feature distillation loss.
                                     0.0 disables distillation. Default: 0.0.
        teacher_channels (int): Teacher feature channels for distillation.
                                 Only used if distill_loss_weight > 0.
        **kwargs: Remaining args passed to AnchorFreeHead / FCOSHead.

    Example config (LTDNet_AI_TODv2.py snippet):
        bbox_head=dict(
            type='LTDNetHead',
            num_classes=8,
            in_channels=96,
            stacked_convs=2,
            feat_channels=96,
            use_ghost_cls=True,
            use_repconv_reg=True,
            deploy=False,                  # set True for export
            distill_loss_weight=0.5,       # enable distillation if needed
            teacher_channels=96,
            dcn_on_last_conv=True,
            ...
        )
    """

    def __init__(self,
                 num_classes,
                 in_channels,
                 # --- Strategy 1 & 2: asymmetric head ---
                 use_ghost_cls=True,
                 # --- Strategy 3: re-parameterization ---
                 use_repconv_reg=True,
                 deploy=False,
                 # --- Strategy 4: distillation ---
                 distill_loss_weight=0.0,
                 teacher_channels=96,
                 # --- FCOS-specific ---
                 regress_ranges=((-1, 64), (64, 128), (128, 256), (256, 512),
                                 (512, INF)),
                 center_sampling=False,
                 center_sample_radius=1.5,
                 norm_on_bbox=False,
                 centerness_on_reg=False,
                 loss_cls=dict(
                     type='FocalLoss',
                     use_sigmoid=True,
                     gamma=2.0,
                     alpha=0.25,
                     loss_weight=1.0),
                 loss_bbox=dict(type='IoULoss', loss_weight=1.0),
                 loss_centerness=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=True,
                     loss_weight=1.0),
                 norm_cfg=dict(type='GN', num_groups=32, requires_grad=True),
                 init_cfg=dict(
                     type='Normal',
                     layer='Conv2d',
                     std=0.01,
                     override=dict(
                         type='Normal',
                         name='conv_cls',
                         std=0.01,
                         bias_prob=0.01)),
                 **kwargs):

        self.use_ghost_cls = use_ghost_cls
        self.use_repconv_reg = use_repconv_reg
        self.deploy = deploy
        self.distill_loss_weight = distill_loss_weight
        self.teacher_channels = teacher_channels

        self.regress_ranges = regress_ranges
        self.center_sampling = center_sampling
        self.center_sample_radius = center_sample_radius
        self.norm_on_bbox = norm_on_bbox
        self.centerness_on_reg = centerness_on_reg

        super().__init__(
            num_classes,
            in_channels,
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            norm_cfg=norm_cfg,
            init_cfg=init_cfg,
            **kwargs)

        self.loss_centerness = build_loss(loss_centerness)

        # Strategy 4: distillation loss module (only if enabled)
        if self.distill_loss_weight > 0:
            self.distill_loss_fn = FeatureDistillationLoss(
                student_channels=self.feat_channels,
                teacher_channels=self.teacher_channels,
                loss_weight=self.distill_loss_weight)
        else:
            self.distill_loss_fn = None

    # -------------------------------------------------------------------------
    # Strategy 1 & 2: Override _init_cls_convs and _init_reg_convs
    # -------------------------------------------------------------------------
    def _init_cls_convs(self):
        """Classification branch: use GhostConv for lightweight feature extraction.
        
        Strategy 1 (GhostConv) + Strategy 2 (asymmetric — cls is lighter than reg).
        The last conv in cls does NOT use DCN (unlike reg); this is intentional
        since classification needs channel-level semantics, not spatial offsets.
        """
        self.cls_convs = nn.ModuleList()
        for i in range(self.stacked_convs):
            chn = self.in_channels if i == 0 else self.feat_channels
            if self.use_ghost_cls:
                # Strategy 1: GhostConv — ~50% FLOPs of standard conv
                self.cls_convs.append(
                    GhostConvModule(
                        chn,
                        self.feat_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        bias=self.conv_bias,
                        norm_cfg=self.norm_cfg))
            else:
                # Fallback: standard ConvModule
                from mmcv.cnn import ConvModule as _CM
                self.cls_convs.append(
                    _CM(chn, self.feat_channels, 3,
                        stride=1, padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        bias=self.conv_bias))

    def _init_reg_convs(self):
        """Regression branch: keep DCN on last layer + optional RepConv.
        
        Strategy 2 (asymmetric — reg is heavier, keeps DCN for spatial precision).
        Strategy 3 (RepConv multi-branch for non-DCN layers during training).
        """
        self.reg_convs = nn.ModuleList()
        for i in range(self.stacked_convs):
            chn = self.in_channels if i == 0 else self.feat_channels

            is_last = (i == self.stacked_convs - 1)

            if self.dcn_on_last_conv and is_last:
                # Strategy 2: last reg layer keeps DCN for spatial accuracy
                from mmcv.cnn import ConvModule as _CM
                self.reg_convs.append(
                    _CM(chn, self.feat_channels, 3,
                        stride=1, padding=1,
                        conv_cfg=dict(type='DCNv2'),
                        norm_cfg=self.norm_cfg,
                        bias=self.conv_bias))
            elif self.use_repconv_reg and chn == self.feat_channels:
                # Strategy 3: RepConv for non-first, non-DCN layers
                # (RepConv requires in_channels == out_channels)
                self.reg_convs.append(
                    RepConvBlock(self.feat_channels, deploy=self.deploy))
            else:
                # First layer or fallback: standard conv
                from mmcv.cnn import ConvModule as _CM
                self.reg_convs.append(
                    _CM(chn, self.feat_channels, 3,
                        stride=1, padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        bias=self.conv_bias))

    def _init_layers(self):
        """Initialize all head layers."""
        self._init_cls_convs()
        self._init_reg_convs()
        self._init_predictor()
        # centerness predictor (standard conv, same as FCOS)
        self.conv_centerness = nn.Conv2d(self.feat_channels, 1, 3, padding=1)
        self.scales = nn.ModuleList([Scale(1.0) for _ in self.strides])

    # -------------------------------------------------------------------------
    # Forward — same logic as FCOSHead
    # -------------------------------------------------------------------------
    def forward(self, feats):
        return multi_apply(self.forward_single, feats, self.scales,
                           self.strides)

    def forward_single(self, x, scale, stride):
        cls_feat = x
        reg_feat = x

        # Classification branch (GhostConv, lightweight)
        for cls_conv in self.cls_convs:
            cls_feat = cls_conv(cls_feat)

        # Regression branch (standard/DCN + optional RepConv)
        for reg_conv in self.reg_convs:
            reg_feat = reg_conv(reg_feat)

        # Predictions
        cls_score = self.conv_cls(cls_feat)
        bbox_pred = self.conv_reg(reg_feat)

        if self.centerness_on_reg:
            centerness = self.conv_centerness(reg_feat)
        else:
            centerness = self.conv_centerness(cls_feat)

        bbox_pred = scale(bbox_pred).float()
        if self.norm_on_bbox:
            bbox_pred = bbox_pred.clamp(min=0)
            if not self.training:
                bbox_pred *= stride
        else:
            bbox_pred = bbox_pred.exp()

        return cls_score, bbox_pred, centerness

    # -------------------------------------------------------------------------
    # Strategy 3: Switch all RepConv blocks to deploy mode after training
    # -------------------------------------------------------------------------
    def switch_to_deploy(self):
        """Fuse all RepConvBlock branches into single 3×3 convs.

        Call this once after training is complete, before exporting the model
        or running inference. This reduces both FLOPs and latency.

        Example:
            model.bbox_head.switch_to_deploy()
            torch.save(model.state_dict(), 'ltdnet_deploy.pth')
        """
        for m in self.reg_convs:
            if isinstance(m, RepConvBlock):
                m.switch_to_deploy()
        self.deploy = True
        print('[LTDNetHead] Switched to deploy mode: RepConv branches fused.')

    # -------------------------------------------------------------------------
    # Strategy 4: Distillation loss computation
    # -------------------------------------------------------------------------
    def compute_distill_loss(self, student_feats, teacher_feats):
        """Compute feature-level knowledge distillation loss.

        Call this in the detector's loss() method when distillation is enabled.
        Pass the intermediate feature maps from student and teacher at each FPN
        level.

        Args:
            student_feats (list[Tensor]): Student FPN features, each (N,C,H,W).
            teacher_feats (list[Tensor]): Teacher FPN features, each (N,C,H,W).

        Returns:
            Tensor: Total distillation loss (sum over FPN levels).
        """
        if self.distill_loss_fn is None:
            return torch.tensor(0.0)

        total_loss = sum(
            self.distill_loss_fn(s, t)
            for s, t in zip(student_feats, teacher_feats))
        return total_loss

    # -------------------------------------------------------------------------
    # Loss — same as FCOSHead, distillation added as extra term
    # -------------------------------------------------------------------------
    @force_fp32(apply_to=('cls_scores', 'bbox_preds', 'centernesses'))
    def loss(self,
             cls_scores,
             bbox_preds,
             centernesses,
             gt_bboxes,
             gt_labels,
             img_metas,
             gt_bboxes_ignore=None,
             student_feats=None,
             teacher_feats=None):
        """Loss with optional distillation.

        All standard FCOS losses are computed first. If distillation is enabled
        and student/teacher features are supplied, the distillation loss is
        added on top.
        """
        assert len(cls_scores) == len(bbox_preds) == len(centernesses)
        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        all_level_points = self.prior_generator.grid_priors(
            featmap_sizes,
            dtype=bbox_preds[0].dtype,
            device=bbox_preds[0].device)
        labels, bbox_targets = self.get_targets(all_level_points, gt_bboxes,
                                                gt_labels)

        num_imgs = cls_scores[0].size(0)
        flatten_cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(-1, self.cls_out_channels)
            for cls_score in cls_scores]
        flatten_bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(-1, 4)
            for bbox_pred in bbox_preds]
        flatten_centerness = [
            centerness.permute(0, 2, 3, 1).reshape(-1)
            for centerness in centernesses]

        flatten_cls_scores = torch.cat(flatten_cls_scores)
        flatten_bbox_preds = torch.cat(flatten_bbox_preds)
        flatten_centerness = torch.cat(flatten_centerness)
        flatten_labels = torch.cat(labels)
        flatten_bbox_targets = torch.cat(bbox_targets)
        flatten_points = torch.cat(
            [points.repeat(num_imgs, 1) for points in all_level_points])

        bg_class_ind = self.num_classes
        pos_inds = ((flatten_labels >= 0)
                    & (flatten_labels < bg_class_ind)).nonzero().reshape(-1)
        num_pos = torch.tensor(
            len(pos_inds), dtype=torch.float, device=bbox_preds[0].device)
        num_pos = max(reduce_mean(num_pos), 1.0)

        loss_cls = self.loss_cls(
            flatten_cls_scores, flatten_labels, avg_factor=num_pos)

        pos_bbox_preds = flatten_bbox_preds[pos_inds]
        pos_centerness = flatten_centerness[pos_inds]
        pos_bbox_targets = flatten_bbox_targets[pos_inds]
        pos_centerness_targets = self.centerness_target(pos_bbox_targets)
        centerness_denorm = max(
            reduce_mean(pos_centerness_targets.sum().detach()), 1e-6)

        if len(pos_inds) > 0:
            pos_points = flatten_points[pos_inds]
            pos_decoded_bbox_preds = self.bbox_coder.decode(
                pos_points, pos_bbox_preds)
            pos_decoded_target_preds = self.bbox_coder.decode(
                pos_points, pos_bbox_targets)
            loss_bbox = self.loss_bbox(
                pos_decoded_bbox_preds,
                pos_decoded_target_preds,
                weight=pos_centerness_targets,
                avg_factor=centerness_denorm)
            loss_centerness = self.loss_centerness(
                pos_centerness, pos_centerness_targets, avg_factor=num_pos)
        else:
            loss_bbox = pos_bbox_preds.sum()
            loss_centerness = pos_centerness.sum()

        losses = dict(
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            loss_centerness=loss_centerness)

        # Strategy 4: Add distillation loss if enabled
        if (self.distill_loss_fn is not None
                and student_feats is not None
                and teacher_feats is not None):
            loss_distill = self.compute_distill_loss(student_feats, teacher_feats)
            losses['loss_distill'] = loss_distill

        return losses

    # -------------------------------------------------------------------------
    # Copied from FCOSHead (unchanged)
    # -------------------------------------------------------------------------
    def get_targets(self, points, gt_bboxes_list, gt_labels_list):
        assert len(points) == len(self.regress_ranges)
        num_levels = len(points)
        expanded_regress_ranges = [
            points[i].new_tensor(self.regress_ranges[i])[None].expand_as(
                points[i]) for i in range(num_levels)]
        concat_regress_ranges = torch.cat(expanded_regress_ranges, dim=0)
        concat_points = torch.cat(points, dim=0)
        num_points = [center.size(0) for center in points]
        labels_list, bbox_targets_list = multi_apply(
            self._get_target_single,
            gt_bboxes_list, gt_labels_list,
            points=concat_points,
            regress_ranges=concat_regress_ranges,
            num_points_per_lvl=num_points)
        labels_list = [labels.split(num_points, 0) for labels in labels_list]
        bbox_targets_list = [
            bbox_targets.split(num_points, 0)
            for bbox_targets in bbox_targets_list]
        concat_lvl_labels, concat_lvl_bbox_targets = [], []
        for i in range(num_levels):
            concat_lvl_labels.append(
                torch.cat([labels[i] for labels in labels_list]))
            bbox_targets = torch.cat(
                [bbox_targets[i] for bbox_targets in bbox_targets_list])
            if self.norm_on_bbox:
                bbox_targets = bbox_targets / self.strides[i]
            concat_lvl_bbox_targets.append(bbox_targets)
        return concat_lvl_labels, concat_lvl_bbox_targets

    def _get_target_single(self, gt_bboxes, gt_labels, points, regress_ranges,
                           num_points_per_lvl):
        num_points = points.size(0)
        num_gts = gt_labels.size(0)
        if num_gts == 0:
            return gt_labels.new_full((num_points,), self.num_classes), \
                   gt_bboxes.new_zeros((num_points, 4))
        areas = (gt_bboxes[:, 2] - gt_bboxes[:, 0]) * (
            gt_bboxes[:, 3] - gt_bboxes[:, 1])
        areas = areas[None].repeat(num_points, 1)
        regress_ranges = regress_ranges[:, None, :].expand(
            num_points, num_gts, 2)
        gt_bboxes = gt_bboxes[None].expand(num_points, num_gts, 4)
        xs, ys = points[:, 0], points[:, 1]
        xs = xs[:, None].expand(num_points, num_gts)
        ys = ys[:, None].expand(num_points, num_gts)
        left = xs - gt_bboxes[..., 0]
        right = gt_bboxes[..., 2] - xs
        top = ys - gt_bboxes[..., 1]
        bottom = gt_bboxes[..., 3] - ys
        bbox_targets = torch.stack((left, top, right, bottom), -1)
        if self.center_sampling:
            radius = self.center_sample_radius
            center_xs = (gt_bboxes[..., 0] + gt_bboxes[..., 2]) / 2
            center_ys = (gt_bboxes[..., 1] + gt_bboxes[..., 3]) / 2
            center_gts = torch.zeros_like(gt_bboxes)
            stride = center_xs.new_zeros(center_xs.shape)
            lvl_begin = 0
            for lvl_idx, num_points_lvl in enumerate(num_points_per_lvl):
                lvl_end = lvl_begin + num_points_lvl
                stride[lvl_begin:lvl_end] = self.strides[lvl_idx] * radius
                lvl_begin = lvl_end
            x_mins = center_xs - stride
            y_mins = center_ys - stride
            x_maxs = center_xs + stride
            y_maxs = center_ys + stride
            center_gts[..., 0] = torch.where(x_mins > gt_bboxes[..., 0],
                                             x_mins, gt_bboxes[..., 0])
            center_gts[..., 1] = torch.where(y_mins > gt_bboxes[..., 1],
                                             y_mins, gt_bboxes[..., 1])
            center_gts[..., 2] = torch.where(x_maxs > gt_bboxes[..., 2],
                                             gt_bboxes[..., 2], x_maxs)
            center_gts[..., 3] = torch.where(y_maxs > gt_bboxes[..., 3],
                                             gt_bboxes[..., 3], y_maxs)
            cb_dist_left = xs - center_gts[..., 0]
            cb_dist_right = center_gts[..., 2] - xs
            cb_dist_top = ys - center_gts[..., 1]
            cb_dist_bottom = center_gts[..., 3] - ys
            center_bbox = torch.stack(
                (cb_dist_left, cb_dist_top, cb_dist_right, cb_dist_bottom), -1)
            inside_gt_bbox_mask = center_bbox.min(-1)[0] > 0
        else:
            inside_gt_bbox_mask = bbox_targets.min(-1)[0] > 0
        max_regress_distance = bbox_targets.max(-1)[0]
        inside_regress_range = (
            (max_regress_distance >= regress_ranges[..., 0])
            & (max_regress_distance <= regress_ranges[..., 1]))
        areas[inside_gt_bbox_mask == 0] = INF
        areas[inside_regress_range == 0] = INF
        min_area, min_area_inds = areas.min(dim=1)
        labels = gt_labels[min_area_inds]
        labels[min_area == INF] = self.num_classes
        bbox_targets = bbox_targets[range(num_points), min_area_inds]
        return labels, bbox_targets

    def centerness_target(self, pos_bbox_targets):
        left_right = pos_bbox_targets[:, [0, 2]]
        top_bottom = pos_bbox_targets[:, [1, 3]]
        if len(left_right) == 0:
            centerness_targets = left_right[..., 0]
        else:
            centerness_targets = (
                left_right.min(dim=-1)[0] / left_right.max(dim=-1)[0]) * (
                    top_bottom.min(dim=-1)[0] / top_bottom.max(dim=-1)[0])
        return torch.sqrt(centerness_targets)

    def _get_points_single(self, featmap_size, stride, dtype, device,
                           flatten=False):
        warnings.warn(
            '`_get_points_single` in `LTDNetHead` will be deprecated soon.')
        y, x = super()._get_points_single(featmap_size, stride, dtype, device)
        points = torch.stack((x.reshape(-1) * stride, y.reshape(-1) * stride),
                             dim=-1) + stride // 2
        return points
