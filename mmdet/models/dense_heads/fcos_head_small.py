# mmdet/models/dense_heads/fcos_head_small.py
# 精度改进方案三的核心文件：放到 mmdet/models/dense_heads/ 目录下
#
# 改进了三处 FCOSHead 原始逻辑：
# 1. centerness_target：高斯形式，对小目标更有区分度
# 2. _get_target_single：自适应 center_sample_radius
# 3. 对应新参数：use_adaptive_radius / use_gaussian_centerness

import warnings
import torch
import torch.nn as nn
from mmcv.cnn import Scale
from mmcv.runner import force_fp32

from mmdet.core import multi_apply, reduce_mean
from ..builder import HEADS, build_loss
from .anchor_free_head import AnchorFreeHead

INF = 1e8


@HEADS.register_module()
class FCOSHeadSmall(AnchorFreeHead):
    """FCOS head with small-object specific improvements.

    Two targeted changes vs original FCOSHead:

    1. Gaussian centerness target
       Original: sqrt(min(l,r)/max(l,r) * min(t,b)/max(t,b))
       For a 4x4 pixel ship, l≈r and t≈b, so centerness ≈ 1 for ALL
       positive samples — no quality signal. Gaussian form:
         centerness = exp(-alpha * dist_to_center / circumradius)
       decays smoothly from center outward, always meaningful.

    2. Adaptive center sampling radius
       Original: all GTs use the same radius=1.5 * stride
       Small ships get very few positive samples (sometimes 1).
       Adaptive radius = clamp(sqrt(area) / stride / 2, min=1.5, max=3.0)
       so small ships get more positive samples while large ships stay tight.

    Args:
        use_adaptive_radius (bool): Enable adaptive per-GT radius. Default: True.
        center_sample_radius_max (float): Upper bound for adaptive radius.
        use_gaussian_centerness (bool): Use Gaussian centerness. Default: True.
        gaussian_centerness_alpha (float): Decay rate. Default: 2.0.
        All other args: identical to FCOSHead.
    """

    def __init__(self,
                 num_classes,
                 in_channels,
                 regress_ranges=((-1, 64), (64, 128), (128, 256), (256, 512),
                                 (512, INF)),
                 center_sampling=False,
                 center_sample_radius=1.5,
                 center_sample_radius_max=3.0,
                 use_adaptive_radius=True,
                 use_gaussian_centerness=True,
                 gaussian_centerness_alpha=2.0,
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

        self.regress_ranges = regress_ranges
        self.center_sampling = center_sampling
        self.center_sample_radius = center_sample_radius
        self.center_sample_radius_max = center_sample_radius_max
        self.use_adaptive_radius = use_adaptive_radius
        self.use_gaussian_centerness = use_gaussian_centerness
        self.gaussian_centerness_alpha = gaussian_centerness_alpha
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

    def _init_layers(self):
        super()._init_layers()
        self.conv_centerness = nn.Conv2d(self.feat_channels, 1, 3, padding=1)
        self.scales = nn.ModuleList([Scale(1.0) for _ in self.strides])

    def forward(self, feats):
        return multi_apply(self.forward_single, feats, self.scales,
                           self.strides)

    def forward_single(self, x, scale, stride):
        cls_score, bbox_pred, cls_feat, reg_feat = super().forward_single(x)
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

    @force_fp32(apply_to=('cls_scores', 'bbox_preds', 'centernesses'))
    def loss(self, cls_scores, bbox_preds, centernesses,
             gt_bboxes, gt_labels, img_metas, gt_bboxes_ignore=None):

        assert len(cls_scores) == len(bbox_preds) == len(centernesses)
        featmap_sizes = [f.size()[-2:] for f in cls_scores]
        all_level_points = self.prior_generator.grid_priors(
            featmap_sizes,
            dtype=bbox_preds[0].dtype,
            device=bbox_preds[0].device)
        labels, bbox_targets = self.get_targets(
            all_level_points, gt_bboxes, gt_labels)

        num_imgs = cls_scores[0].size(0)
        flatten_cls_scores = torch.cat([
            s.permute(0, 2, 3, 1).reshape(-1, self.cls_out_channels)
            for s in cls_scores])
        flatten_bbox_preds = torch.cat([
            b.permute(0, 2, 3, 1).reshape(-1, 4) for b in bbox_preds])
        flatten_centerness = torch.cat([
            c.permute(0, 2, 3, 1).reshape(-1) for c in centernesses])
        flatten_labels = torch.cat(labels)
        flatten_bbox_targets = torch.cat(bbox_targets)
        flatten_points = torch.cat(
            [p.repeat(num_imgs, 1) for p in all_level_points])

        bg_class_ind = self.num_classes
        pos_inds = ((flatten_labels >= 0)
                    & (flatten_labels < bg_class_ind)).nonzero().reshape(-1)
        num_pos = torch.tensor(
            len(pos_inds), dtype=torch.float, device=bbox_preds[0].device)
        num_pos = max(reduce_mean(num_pos), 1.0)

        loss_cls = self.loss_cls(
            flatten_cls_scores, flatten_labels, avg_factor=num_pos)

        pos_bbox_preds   = flatten_bbox_preds[pos_inds]
        pos_centerness   = flatten_centerness[pos_inds]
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
            loss_bbox      = pos_bbox_preds.sum()
            loss_centerness = pos_centerness.sum()

        return dict(
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            loss_centerness=loss_centerness)

    # -------------------------------------------------------------------------
    # Improvement 1: Gaussian centerness target
    # -------------------------------------------------------------------------
    def centerness_target(self, pos_bbox_targets):
        """Centerness target with Gaussian form for tiny objects.

        pos_bbox_targets: (N, 4) — (left, top, right, bottom) distances
        from the sampling point to the gt box edges.
        """
        left_right = pos_bbox_targets[:, [0, 2]]   # (N, 2)
        top_bottom = pos_bbox_targets[:, [1, 3]]   # (N, 2)

        if len(left_right) == 0:
            return left_right[..., 0]

        if self.use_gaussian_centerness:
            # Offset of sampling point from box center:
            #   center_x = (r - l) / 2,  center_y = (b - t) / 2
            cx = (left_right[:, 1] - left_right[:, 0]) / 2   # >0: right of center
            cy = (top_bottom[:, 1] - top_bottom[:, 0]) / 2
            dist = torch.sqrt(cx ** 2 + cy ** 2 + 1e-6)

            # Half-diagonal of the gt box (circumradius proxy)
            w = left_right.sum(-1)    # l + r = width
            h = top_bottom.sum(-1)    # t + b = height
            circumradius = torch.sqrt(w ** 2 + h ** 2 + 1e-6) / 2

            # Gaussian decay from center; alpha controls how fast it drops
            return torch.exp(
                -self.gaussian_centerness_alpha * dist / (circumradius + 1e-6)
            ).clamp(0.0, 1.0)
        else:
            # Original FCOS formula
            ct = (left_right.min(-1)[0] / left_right.max(-1)[0]) * \
                 (top_bottom.min(-1)[0] / top_bottom.max(-1)[0])
            return torch.sqrt(ct)

    # -------------------------------------------------------------------------
    # Improvement 2: Adaptive center sampling radius
    # -------------------------------------------------------------------------
    def _get_target_single(self, gt_bboxes, gt_labels, points, regress_ranges,
                           num_points_per_lvl):
        num_points = points.size(0)
        num_gts    = gt_labels.size(0)
        if num_gts == 0:
            return gt_labels.new_full((num_points,), self.num_classes), \
                   gt_bboxes.new_zeros((num_points, 4))

        areas = (gt_bboxes[:, 2] - gt_bboxes[:, 0]) * (
            gt_bboxes[:, 3] - gt_bboxes[:, 1])
        areas_expand = areas[None].repeat(num_points, 1)
        rr = regress_ranges[:, None, :].expand(num_points, num_gts, 2)
        gt_exp = gt_bboxes[None].expand(num_points, num_gts, 4)
        xs = points[:, 0][:, None].expand(num_points, num_gts)
        ys = points[:, 1][:, None].expand(num_points, num_gts)

        left   = xs - gt_exp[..., 0]
        right  = gt_exp[..., 2] - xs
        top    = ys - gt_exp[..., 1]
        bottom = gt_exp[..., 3] - ys
        bbox_targets = torch.stack((left, top, right, bottom), -1)

        if self.center_sampling:
            cx = (gt_exp[..., 0] + gt_exp[..., 2]) / 2
            cy = (gt_exp[..., 1] + gt_exp[..., 3]) / 2
            center_gts = torch.zeros_like(gt_exp)
            stride_buf  = cx.new_zeros(cx.shape)

            lvl_begin = 0
            for lvl_idx, npl in enumerate(num_points_per_lvl):
                lvl_end = lvl_begin + npl
                s = self.strides[lvl_idx]

                if self.use_adaptive_radius:
                    # Per-GT adaptive radius, broadcast to (1, num_gts)
                    r = torch.clamp(
                        torch.sqrt(areas) / s / 2,
                        min=self.center_sample_radius,
                        max=self.center_sample_radius_max)   # (num_gts,)
                    stride_buf[lvl_begin:lvl_end] = r[None, :] * s
                else:
                    stride_buf[lvl_begin:lvl_end] = s * self.center_sample_radius
                lvl_begin = lvl_end

            center_gts[..., 0] = torch.clamp(cx - stride_buf, min=gt_exp[..., 0])
            center_gts[..., 1] = torch.clamp(cy - stride_buf, min=gt_exp[..., 1])
            center_gts[..., 2] = torch.clamp(cx + stride_buf, max=gt_exp[..., 2])
            center_gts[..., 3] = torch.clamp(cy + stride_buf, max=gt_exp[..., 3])

            cb = torch.stack([
                xs - center_gts[..., 0],
                ys - center_gts[..., 1],
                center_gts[..., 2] - xs,
                center_gts[..., 3] - ys], -1)
            inside_gt_bbox_mask = cb.min(-1)[0] > 0
        else:
            inside_gt_bbox_mask = bbox_targets.min(-1)[0] > 0

        max_regress_distance = bbox_targets.max(-1)[0]
        inside_regress_range = (
            (max_regress_distance >= rr[..., 0])
            & (max_regress_distance <= rr[..., 1]))

        areas_expand[inside_gt_bbox_mask == 0] = INF
        areas_expand[inside_regress_range == 0] = INF
        min_area, min_area_inds = areas_expand.min(dim=1)
        labels = gt_labels[min_area_inds]
        labels[min_area == INF] = self.num_classes
        bbox_targets = bbox_targets[range(num_points), min_area_inds]
        return labels, bbox_targets

    def get_targets(self, points, gt_bboxes_list, gt_labels_list):
        assert len(points) == len(self.regress_ranges)
        num_levels = len(points)
        expanded_regress_ranges = [
            points[i].new_tensor(self.regress_ranges[i])[None].expand_as(
                points[i]) for i in range(num_levels)]
        concat_regress_ranges = torch.cat(expanded_regress_ranges, dim=0)
        concat_points = torch.cat(points, dim=0)
        num_points = [c.size(0) for c in points]
        labels_list, bbox_targets_list = multi_apply(
            self._get_target_single,
            gt_bboxes_list, gt_labels_list,
            points=concat_points,
            regress_ranges=concat_regress_ranges,
            num_points_per_lvl=num_points)
        labels_list = [l.split(num_points, 0) for l in labels_list]
        bbox_targets_list = [b.split(num_points, 0) for b in bbox_targets_list]
        concat_lvl_labels, concat_lvl_bbox_targets = [], []
        for i in range(num_levels):
            concat_lvl_labels.append(
                torch.cat([l[i] for l in labels_list]))
            bt = torch.cat([b[i] for b in bbox_targets_list])
            if self.norm_on_bbox:
                bt = bt / self.strides[i]
            concat_lvl_bbox_targets.append(bt)
        return concat_lvl_labels, concat_lvl_bbox_targets

    def _get_points_single(self, featmap_size, stride, dtype, device,
                           flatten=False):
        warnings.warn('`_get_points_single` in `FCOSHeadSmall` will be deprecated.')
        y, x = super()._get_points_single(featmap_size, stride, dtype, device)
        points = torch.stack(
            (x.reshape(-1) * stride, y.reshape(-1) * stride), dim=-1
        ) + stride // 2
        return points
