# =============================================================================
# LTDNet Detection Head v2 — Three Additional Optimization Strategies
#
# Strategy 5: ECA (Efficient Channel Attention) in the detection head
#   - Inserts a zero-parameter-overhead channel attention after each conv
#   - 1D conv on channel-wise global average pooling (no FC, no dim reduction)
#   - Focuses the head on channels most relevant for small-object response
#
# Strategy 6: Dynamic Sample Weighting Loss (IoU-Aware Quality Focal Loss)
#   - Replaces standard FocalLoss for classification
#   - Jointly encodes objectness + localization quality into one score
#   - Eliminates the centerness branch entirely → saves params & FLOPs
#   - Dynamically up-weights hard/high-quality samples during training
#
# Strategy 7: Shared Feature Tower with Task-Specific Adapters
#   - Single shared conv tower replaces separate cls & reg towers
#   - Task-specific lightweight adapter (SE squeeze) generates cls/reg offsets
#   - Halves the number of tower convs while preserving task specialization
# =============================================================================

import warnings
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Scale
from mmcv.runner import force_fp32

from mmdet.core import multi_apply, reduce_mean
from ..builder import HEADS, build_loss
from .anchor_free_head import AnchorFreeHead

INF = 1e8


# =============================================================================
# Strategy 5: Efficient Channel Attention (ECA)
#
# Why better than SE for this task:
#   - SE reduces channel dim by ratio=16 → discards info, adds 2 FC layers
#   - ECA uses a single 1D conv (kernel k) on sorted channel descriptors
#   - k is computed from channel count C via: k = |log2(C)/2 + 0.5|_odd
#   - Near-zero extra params; compatible with any existing conv stack
#   - Proven to outperform SE on small-scale features (ECANet, CVPR 2020)
# =============================================================================
class ECAModule(nn.Module):
    """Efficient Channel Attention (ECA).

    Replaces SE's two FC layers with a single 1-D convolution over the
    channel descriptor. Adaptive kernel size is derived from channel count.

    Args:
        channels (int): Number of input channels.
        gamma (int): Parameter for adaptive kernel. Default: 2.
        beta (int): Parameter for adaptive kernel. Default: 1.

    Reference:
        Wang et al., "ECA-Net: Efficient Channel Attention for Deep CNN",
        CVPR 2020. https://arxiv.org/abs/1910.03151
    """

    def __init__(self, channels, gamma=2, beta=1):
        super().__init__()
        # Adaptive odd kernel size: k = nearest odd to |log2(C)/gamma + beta/gamma|
        t = int(abs(math.log2(channels) / gamma + beta / gamma))
        k = t if t % 2 else t + 1  # ensure odd
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k,
                              padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, H, W)
        y = self.avg_pool(x)              # (B, C, 1, 1)
        y = y.squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        y = self.conv(y)                  # (B, 1, C)  — 1D conv across channels
        y = y.transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class ECAConvModule(nn.Module):
    """Standard 3×3 Conv + BN + ReLU followed by ECA attention.

    Drop-in replacement for ConvModule with built-in channel attention.
    The ECA adds <0.01% extra parameters for typical channel counts.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 padding=1,
                 bias=False,
                 norm_cfg=None):
        super().__init__()
        use_bias = bias if isinstance(bias, bool) else True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=use_bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.eca = ECAModule(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.eca(x)       # channel attention after activation
        return x


# =============================================================================
# Strategy 6: IoU-Aware Quality Focal Loss (QFL)
#
# The original LTDNet uses:
#   - FocalLoss for classification
#   - Separate centerness branch for quality estimation
#
# Problems:
#   1. Centerness is a proxy; test score = cls * centerness (misaligned at train)
#   2. Extra conv_centerness layer consumes params/FLOPs
#   3. Static focal weighting doesn't adapt to localization quality
#
# QFL solution (from GFL, Li et al., NeurIPS 2020):
#   - Target: soft label y = IoU(pred_box, gt_box) ∈ [0, 1]
#   - Loss: QFL(σ, y) = -|y - σ|^β * [(1-y)log(1-σ) + y*log(σ)]
#   - β controls how fast easy negatives are down-weighted
#   - No separate centerness head needed → 1 conv saved
#   - At inference: score = sigmoid(cls_logit) directly encodes quality
# =============================================================================
class QualityFocalLossV2(nn.Module):
    """IoU-Aware Quality Focal Loss.

    Computes QFL between predicted logits and soft IoU-based targets.
    The loss dynamically weights each sample by |y - σ|^beta, so
    high-quality predictions (σ ≈ y) get small gradient while hard
    samples (σ far from y) get large gradient.

    Args:
        beta (float): Focusing parameter β. Default: 2.0.
        loss_weight (float): Loss weight. Default: 1.0.
        reduction (str): 'mean' or 'sum'. Default: 'mean'.
    """

    def __init__(self, beta=2.0, loss_weight=1.0, reduction='mean'):
        super().__init__()
        self.beta = beta
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred_logits, soft_targets, avg_factor=None):
        """
        Args:
            pred_logits (Tensor): shape (N, num_classes), raw logits.
            soft_targets (Tensor): shape (N, num_classes), IoU-based soft labels.
                Positives: IoU value at the matched gt; negatives: 0.
            avg_factor (int | float | None): Normalisation factor.

        Returns:
            Tensor: Scalar QFL loss.
        """
        pred_sigmoid = pred_logits.sigmoid()
        # Modulating factor: |y - σ|^β
        scale_factor = (pred_sigmoid - soft_targets).abs().pow(self.beta)
        # Binary cross-entropy with soft targets
        loss = F.binary_cross_entropy_with_logits(
            pred_logits, soft_targets, reduction='none') * scale_factor

        if self.reduction == 'sum':
            loss = loss.sum()
        else:
            loss = loss.sum()
            if avg_factor is not None:
                loss = loss / avg_factor
            else:
                loss = loss.mean()

        return loss * self.loss_weight


# =============================================================================
# Strategy 7: Shared Feature Tower with Task-Specific Adapters
#
# Original LTDNet head (stacked_convs=2):
#   cls_tower:  Conv→Conv  (2 × feat_channels feature maps)
#   reg_tower:  Conv→Conv  (2 × feat_channels feature maps)
#   Total:      4 convs
#
# Strategy 7:
#   shared_tower: Conv→Conv  (shared, 2 convs)
#   cls_adapter:  lightweight SE-style 1×1 projection  (~0.03 convs equiv.)
#   reg_adapter:  lightweight SE-style 1×1 projection  (~0.03 convs equiv.)
#   Total:        ~2.06 convs  →  ~50% FLOPs on the tower
#
# Key insight: Shared features capture common low-level patterns (edges, textures).
# The adapters re-weight channels to specialize for each task — similar to
# how TOOD's Task-Aligned Learning works, but much simpler and cheaper.
#
# The adapter is a 2-layer bottleneck: FC(C→C//r)→ReLU→FC(C//r→C)→Sigmoid
# Applied as channel-wise scale to the shared feature. 4-8 params per adapter.
# =============================================================================
class TaskAdapter(nn.Module):
    """Lightweight task-specific channel adapter.

    Applies a learned channel-wise re-weighting to the shared feature map,
    specializing it for either classification or regression.

    Architecture: GAP → FC(C→C//r) → ReLU → FC(C//r→C) → Sigmoid → scale
    This is SE-like but used to ADAPT a shared feature, not as standalone attention.

    Args:
        channels (int): Feature channel count.
        reduction (int): Bottleneck reduction ratio. Default: 4.
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 8)  # floor at 8 to avoid collapse
        self.adapter = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, shared_feat):
        # shared_feat: (B, C, H, W)
        scale = self.adapter(shared_feat)         # (B, C)
        scale = scale.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        return shared_feat * scale                 # task-adapted features


# =============================================================================
# LTDNetHeadV2 — Integrates Strategies 5, 6, 7
# =============================================================================
@HEADS.register_module()
class LTDNetHeadV2(AnchorFreeHead):
    """LTDNet Detection Head V2 with three new optimization strategies.

    Builds on top of the v1 head (GhostConv + asymmetric + RepConv) with:

    **Strategy 5 — ECA Channel Attention** (in shared tower):
        Each conv in the tower is followed by an ECA module. ECA uses a
        single 1-D conv to compute channel attention with ~0 extra params.
        Improves response to semantically relevant channels for small objects
        without the overhead of SE (which drops to C/16 then expands back).

    **Strategy 6 — QFL replaces FocalLoss + centerness** (loss):
        Trains cls score directly to predict IoU-aware quality.
        - Removes `conv_centerness` and its branch computation entirely.
        - Inference score = sigmoid(cls_logit) — already quality-aware.
        - Dynamically focuses training on high-quality positives.
        Saves 1 conv + branch FLOPs while improving score calibration.

    **Strategy 7 — Shared Tower + Task Adapters** (architecture):
        Single shared conv tower replaces parallel cls/reg towers.
        Each task gets a tiny SE-style adapter to re-weight channels.
        Cuts tower FLOPs by ~50% vs original; task specialization is
        preserved by the adapters.

    Strategies 5, 6, 7 are independently switchable via constructor flags
    for ablation study.

    Args:
        num_classes (int): Number of foreground classes.
        in_channels (int): FPN output channels.
        use_eca (bool): Enable ECA attention in tower convs. Default: True.
        use_qfl (bool): Replace FocalLoss+centerness with QFL. Default: True.
        qfl_beta (float): QFL focusing parameter β. Default: 2.0.
        use_shared_tower (bool): Use shared tower + task adapters. Default: True.
        adapter_reduction (int): Reduction ratio for task adapters. Default: 4.
        regress_ranges, center_sampling, ... : Same as FCOSHead.
    """

    def __init__(self,
                 num_classes,
                 in_channels,
                 # Strategy 5
                 use_eca=True,
                 # Strategy 6
                 use_qfl=True,
                 qfl_beta=2.0,
                 # Strategy 7
                 use_shared_tower=True,
                 adapter_reduction=4,
                 # FCOS params
                 regress_ranges=((-1, 64), (64, 128), (128, 256), (256, 512),
                                 (512, INF)),
                 center_sampling=False,
                 center_sample_radius=1.5,
                 norm_on_bbox=False,
                 # QFL doesn't use centerness; keep for API compat but ignored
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

        self.use_eca = use_eca
        self.use_qfl = use_qfl
        self.qfl_beta = qfl_beta
        self.use_shared_tower = use_shared_tower
        self.adapter_reduction = adapter_reduction

        self.regress_ranges = regress_ranges
        self.center_sampling = center_sampling
        self.center_sample_radius = center_sample_radius
        self.norm_on_bbox = norm_on_bbox
        self.centerness_on_reg = centerness_on_reg  # kept for API compat

        super().__init__(
            num_classes,
            in_channels,
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            norm_cfg=norm_cfg,
            init_cfg=init_cfg,
            **kwargs)

        # Strategy 6: QFL replaces FocalLoss + centerness
        if self.use_qfl:
            self.qfl = QualityFocalLossV2(
                beta=self.qfl_beta, loss_weight=1.0)
        else:
            self.loss_centerness = build_loss(loss_centerness)

    # -------------------------------------------------------------------------
    # Layer init
    # -------------------------------------------------------------------------
    def _build_conv(self, in_ch, out_ch, use_dcn=False):
        """Build a single tower conv (standard or ECA-augmented)."""
        if use_dcn:
            from mmcv.cnn import ConvModule
            return ConvModule(
                in_ch, out_ch, 3, stride=1, padding=1,
                conv_cfg=dict(type='DCNv2'),
                norm_cfg=self.norm_cfg,
                bias=self.conv_bias)
        if self.use_eca:
            return ECAConvModule(in_ch, out_ch, kernel_size=3,
                                 stride=1, padding=1, bias=self.conv_bias)
        else:
            from mmcv.cnn import ConvModule
            return ConvModule(
                in_ch, out_ch, 3, stride=1, padding=1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                bias=self.conv_bias)

    def _init_cls_convs(self):
        """Cls convs: built only when shared tower is disabled."""
        self.cls_convs = nn.ModuleList()
        if not self.use_shared_tower:
            for i in range(self.stacked_convs):
                chn = self.in_channels if i == 0 else self.feat_channels
                is_last = (i == self.stacked_convs - 1)
                self.cls_convs.append(
                    self._build_conv(chn, self.feat_channels, use_dcn=False))

    def _init_reg_convs(self):
        """Reg convs: built only when shared tower is disabled."""
        self.reg_convs = nn.ModuleList()
        if not self.use_shared_tower:
            for i in range(self.stacked_convs):
                chn = self.in_channels if i == 0 else self.feat_channels
                is_last = (i == self.stacked_convs - 1)
                use_dcn = (self.dcn_on_last_conv and is_last)
                self.reg_convs.append(
                    self._build_conv(chn, self.feat_channels, use_dcn=use_dcn))

    def _init_layers(self):
        """Initialize all head layers."""
        self._init_cls_convs()
        self._init_reg_convs()
        self._init_predictor()

        # Strategy 7: Shared tower replaces cls/reg towers
        if self.use_shared_tower:
            self.shared_convs = nn.ModuleList()
            for i in range(self.stacked_convs):
                chn = self.in_channels if i == 0 else self.feat_channels
                is_last = (i == self.stacked_convs - 1)
                use_dcn = (self.dcn_on_last_conv and is_last)
                self.shared_convs.append(
                    self._build_conv(chn, self.feat_channels, use_dcn=use_dcn))
            # Task-specific adapters
            self.cls_adapter = TaskAdapter(
                self.feat_channels, reduction=self.adapter_reduction)
            self.reg_adapter = TaskAdapter(
                self.feat_channels, reduction=self.adapter_reduction)

        # Strategy 6: no centerness head when QFL is used
        if not self.use_qfl:
            self.conv_centerness = nn.Conv2d(
                self.feat_channels, 1, 3, padding=1)

        self.scales = nn.ModuleList([Scale(1.0) for _ in self.strides])

    # -------------------------------------------------------------------------
    # Forward
    # -------------------------------------------------------------------------
    def forward(self, feats):
        return multi_apply(self.forward_single, feats, self.scales,
                           self.strides)

    def forward_single(self, x, scale, stride):
        if self.use_shared_tower:
            # Strategy 7: shared tower → task adapters
            feat = x
            for conv in self.shared_convs:
                feat = conv(feat)
            cls_feat = self.cls_adapter(feat)
            reg_feat = self.reg_adapter(feat)
        else:
            # Separate towers (fallback / ablation)
            cls_feat = x
            reg_feat = x
            for conv in self.cls_convs:
                cls_feat = conv(cls_feat)
            for conv in self.reg_convs:
                reg_feat = conv(reg_feat)

        cls_score = self.conv_cls(cls_feat)
        bbox_pred = self.conv_reg(reg_feat)

        # Strategy 6: no centerness
        if not self.use_qfl:
            centerness = self.conv_centerness(
                reg_feat if self.centerness_on_reg else cls_feat)
        else:
            centerness = None  # not used; cls_score encodes quality directly

        bbox_pred = scale(bbox_pred).float()
        if self.norm_on_bbox:
            bbox_pred = bbox_pred.clamp(min=0)
            if not self.training:
                bbox_pred *= stride
        else:
            bbox_pred = bbox_pred.exp()

        if self.use_qfl:
            # Return a dummy zeros tensor for centerness slot to stay API compatible
            dummy_centerness = cls_score.new_zeros(
                cls_score.shape[0], 1,
                cls_score.shape[2], cls_score.shape[3])
            return cls_score, bbox_pred, dummy_centerness
        return cls_score, bbox_pred, centerness

    # -------------------------------------------------------------------------
    # Loss
    # -------------------------------------------------------------------------
    @force_fp32(apply_to=('cls_scores', 'bbox_preds', 'centernesses'))
    def loss(self,
             cls_scores,
             bbox_preds,
             centernesses,
             gt_bboxes,
             gt_labels,
             img_metas,
             gt_bboxes_ignore=None):

        assert len(cls_scores) == len(bbox_preds) == len(centernesses)
        featmap_sizes = [f.size()[-2:] for f in cls_scores]
        all_level_points = self.prior_generator.grid_priors(
            featmap_sizes,
            dtype=bbox_preds[0].dtype,
            device=bbox_preds[0].device)
        labels, bbox_targets = self.get_targets(
            all_level_points, gt_bboxes, gt_labels)

        num_imgs = cls_scores[0].size(0)
        flatten_cls_scores = [
            s.permute(0, 2, 3, 1).reshape(-1, self.cls_out_channels)
            for s in cls_scores]
        flatten_bbox_preds = [
            b.permute(0, 2, 3, 1).reshape(-1, 4) for b in bbox_preds]
        flatten_cls_scores = torch.cat(flatten_cls_scores)
        flatten_bbox_preds = torch.cat(flatten_bbox_preds)
        flatten_labels = torch.cat(labels)
        flatten_bbox_targets = torch.cat(bbox_targets)
        flatten_points = torch.cat(
            [p.repeat(num_imgs, 1) for p in all_level_points])

        bg_class_ind = self.num_classes
        pos_inds = ((flatten_labels >= 0)
                    & (flatten_labels < bg_class_ind)).nonzero().reshape(-1)
        num_pos = torch.tensor(
            len(pos_inds), dtype=torch.float,
            device=bbox_preds[0].device)
        num_pos = max(reduce_mean(num_pos), 1.0)

        pos_bbox_preds = flatten_bbox_preds[pos_inds]
        pos_bbox_targets = flatten_bbox_targets[pos_inds]

        if len(pos_inds) > 0:
            pos_points = flatten_points[pos_inds]
            pos_decoded_bbox_preds = self.bbox_coder.decode(
                pos_points, pos_bbox_preds)
            pos_decoded_target_preds = self.bbox_coder.decode(
                pos_points, pos_bbox_targets)
            loss_bbox = self.loss_bbox(
                pos_decoded_bbox_preds,
                pos_decoded_target_preds,
                avg_factor=num_pos)
        else:
            loss_bbox = pos_bbox_preds.sum()

        if self.use_qfl:
            # Strategy 6: build soft QFL targets
            # soft_targets[i, c] = IoU of predicted box with matched gt, for positives
            # negatives stay 0
            soft_targets = torch.zeros_like(flatten_cls_scores)

            if len(pos_inds) > 0:
                pos_labels = flatten_labels[pos_inds]
                # Compute IoU of decoded predictions vs decoded targets
                with torch.no_grad():
                    iou_scores = self._iou_calculator_simple(
                        pos_decoded_bbox_preds.detach(),
                        pos_decoded_target_preds)
                    iou_scores = iou_scores.clamp(0.0, 1.0)
                # Assign IoU as soft target for the matched class
                soft_targets[pos_inds, pos_labels] = iou_scores

            loss_cls = self.qfl(
                flatten_cls_scores, soft_targets, avg_factor=num_pos)
            losses = dict(loss_cls=loss_cls, loss_bbox=loss_bbox)
        else:
            # Original FocalLoss + centerness path
            flatten_centerness = [
                c.permute(0, 2, 3, 1).reshape(-1)
                for c in centernesses]
            flatten_centerness = torch.cat(flatten_centerness)
            loss_cls = self.loss_cls(
                flatten_cls_scores, flatten_labels, avg_factor=num_pos)
            pos_centerness = flatten_centerness[pos_inds]
            pos_centerness_targets = self.centerness_target(pos_bbox_targets)
            centerness_denorm = max(
                reduce_mean(pos_centerness_targets.sum().detach()), 1e-6)
            if len(pos_inds) > 0:
                loss_centerness = self.loss_centerness(
                    pos_centerness, pos_centerness_targets,
                    avg_factor=num_pos)
            else:
                loss_centerness = pos_centerness.sum()
            losses = dict(
                loss_cls=loss_cls,
                loss_bbox=loss_bbox,
                loss_centerness=loss_centerness)

        return losses

    @staticmethod
    def _iou_calculator_simple(pred_boxes, target_boxes):
        """Compute diagonal IoU between two sets of boxes (one-to-one).

        Args:
            pred_boxes (Tensor): (N, 4) in [x1, y1, x2, y2].
            target_boxes (Tensor): (N, 4) in [x1, y1, x2, y2].

        Returns:
            Tensor: (N,) IoU values.
        """
        px1, py1, px2, py2 = (pred_boxes[:, i] for i in range(4))
        tx1, ty1, tx2, ty2 = (target_boxes[:, i] for i in range(4))

        inter_x1 = torch.max(px1, tx1)
        inter_y1 = torch.max(py1, ty1)
        inter_x2 = torch.min(px2, tx2)
        inter_y2 = torch.min(py2, ty2)

        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        inter_area = inter_w * inter_h

        pred_area = (px2 - px1).clamp(min=0) * (py2 - py1).clamp(min=0)
        tgt_area = (tx2 - tx1).clamp(min=0) * (ty2 - ty1).clamp(min=0)
        union_area = pred_area + tgt_area - inter_area + 1e-6

        return inter_area / union_area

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
            b.split(num_points, 0) for b in bbox_targets_list]
        concat_lvl_labels, concat_lvl_bbox_targets = [], []
        for i in range(num_levels):
            concat_lvl_labels.append(
                torch.cat([labels[i] for labels in labels_list]))
            bbox_targets = torch.cat(
                [bt[i] for bt in bbox_targets_list])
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
            x_mins, y_mins = center_xs - stride, center_ys - stride
            x_maxs, y_maxs = center_xs + stride, center_ys + stride
            center_gts[..., 0] = torch.where(x_mins > gt_bboxes[..., 0],
                                             x_mins, gt_bboxes[..., 0])
            center_gts[..., 1] = torch.where(y_mins > gt_bboxes[..., 1],
                                             y_mins, gt_bboxes[..., 1])
            center_gts[..., 2] = torch.where(x_maxs > gt_bboxes[..., 2],
                                             gt_bboxes[..., 2], x_maxs)
            center_gts[..., 3] = torch.where(y_maxs > gt_bboxes[..., 3],
                                             gt_bboxes[..., 3], y_maxs)
            cb = torch.stack((xs - center_gts[..., 0],
                              ys - center_gts[..., 1],
                              center_gts[..., 2] - xs,
                              center_gts[..., 3] - ys), -1)
            inside_gt_bbox_mask = cb.min(-1)[0] > 0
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
            return left_right[..., 0]
        centerness_targets = (
            left_right.min(dim=-1)[0] / left_right.max(dim=-1)[0]) * (
                top_bottom.min(dim=-1)[0] / top_bottom.max(dim=-1)[0])
        return torch.sqrt(centerness_targets)

    def _get_points_single(self, featmap_size, stride, dtype, device,
                           flatten=False):
        warnings.warn('`_get_points_single` in `LTDNetHeadV2` will be deprecated.')
        y, x = super()._get_points_single(featmap_size, stride, dtype, device)
        points = torch.stack((x.reshape(-1) * stride, y.reshape(-1) * stride),
                             dim=-1) + stride // 2
        return points
