# ============================================================================
# 精度改进方案三：小目标专用检测头 + Soft-NMS 后处理
#
# 需要先把 fcos_head_small.py 放到 mmdet/models/dense_heads/ 目录，
# 并在 __init__.py 中注册 FCOSHeadSmall（见下方说明）。
#
# 改动点（相对于原始 LTDNet_LEVIR_Ship.py）：
#
# 1. bbox_head.type: FCOSHead → FCOSHeadSmall
#    新增参数：
#    - use_gaussian_centerness=True  高斯 centerness，对小目标质量区分更准
#    - gaussian_centerness_alpha=2.0 衰减速率
#    - use_adaptive_radius=True      自适应正样本划定半径
#    - center_sample_radius_max=3.0  半径上限
#
# 2. FocalLoss alpha: 0.25 → 0.35
#    LEVIR-Ship 单类检测，正负样本极度不平衡，给正样本更大权重
#
# 3. test_cfg.nms: standard NMS → Soft-NMS (gaussian, sigma=0.5)
#    密集停靠船舶场景，标准 NMS 会误压相邻船的框，
#    Soft-NMS 改为按 IoU 平滑衰减分数，提升密集场景召回率
#
# 4. score_thr: 0.05 → 0.03
#    配合 Soft-NMS 使用：Soft-NMS 不会直接删除框，得分会降低，
#    适当降低阈值避免漏检
#
# ── 注册步骤（在服务器上操作一次即可）────────────────────────────────────
# 1. 把 fcos_head_small.py 复制到：
#    /home/zbd/workspace/LTDNet-main/mmdet/models/dense_heads/
#
# 2. 编辑 mmdet/models/dense_heads/__init__.py，加入：
#    from .fcos_head_small import FCOSHeadSmall
#    并在 __all__ 列表中加入 'FCOSHeadSmall'
# ============================================================================

_base_ = [
    '../_base_/datasets/levir_ship_detection.py',
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]

pretrained_path = 'D:\\VSCODE\\ltdnetproject\\LTDNet\\pretrained_checkpoints\\checkpoint-299.pth.tar'

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', img_scale=(512, 512), keep_ratio=True),
    dict(type='RandomFlip',
         flip_ratio=[0.25, 0.25],
         direction=['horizontal', 'vertical']),
    dict(type='PhotoMetricDistortion',
         brightness_delta=32,
         contrast_range=(0.7, 1.3),
         saturation_range=(0.7, 1.3),
         hue_delta=10),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
]

data = dict(train=dict(pipeline=train_pipeline))

model = dict(
    type='FCOS',
    backbone=dict(
        type='repvit_ldy3',
        out_indices=[4, 10, 14, 16],
        pretrained=pretrained_path,
    ),
    neck=dict(
        type='FPN',
        in_channels=[64, 128, 256, 512],
        out_channels=96,
        start_level=1,
        add_extra_convs=False,
        num_outs=3,
        relu_before_extra_convs=True),
    bbox_head=dict(
        # 改动①：FCOSHead → FCOSHeadSmall（含高斯centerness+自适应radius）
        type='FCOSHeadSmall',
        norm_cfg=None,
        num_classes=1,
        in_channels=96,
        stacked_convs=2,
        feat_channels=96,
        strides=[8, 16, 32],
        regress_ranges=((-1, 64), (64, 128), (128, 1e8)),
        norm_on_bbox=True,
        centerness_on_reg=True,
        dcn_on_last_conv=True,
        center_sampling=True,
        conv_bias=True,

        # 小目标专用改进参数
        use_gaussian_centerness=True,    # 高斯 centerness，对极小目标更有区分度
        gaussian_centerness_alpha=2.0,   # 衰减速率，越大中心区越集中
        use_adaptive_radius=True,        # 自适应正样本划定半径
        center_sample_radius=1.5,        # 半径下限（与原始一致）
        center_sample_radius_max=3.0,    # 半径上限（小目标可用更大范围）

        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            # 改动②：alpha 0.25→0.35，LEVIR-Ship 正负样本极度不平衡
            alpha=0.35,
            loss_weight=1.0),
        loss_bbox=dict(type='CIoULoss', loss_weight=1.0),
        loss_centerness=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0)),
    train_cfg=dict(
        assigner=dict(
            type='ATSSAssigner',
            topk=9),
        allowed_border=-1,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        nms_pre=3000,
        min_bbox_size=0,
        # 改动④：阈值适当降低，配合 Soft-NMS 避免漏检
        score_thr=0.03,
        # 改动③：standard NMS → Soft-NMS
        # iou_threshold=0.5 作为高斯衰减的中心点，sigma 控制衰减速率
        # 得分衰减公式：score *= exp(-(iou^2) / sigma)
        nms=dict(type='soft_nms',
                 iou_threshold=0.5,
                 sigma=0.5,
                 min_score=0.001,
                 method='gaussian'),
        max_per_img=3000))

optimizer = dict(
    lr=0.002, paramwise_cfg=dict(bias_lr_mult=2., bias_decay_mult=0.))
optimizer_config = dict(
    _delete_=True, grad_clip=dict(max_norm=35, norm_type=2))

lr_config = dict(
    _delete_=True,
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1.0 / 10,
    min_lr_ratio=1e-5)

runner = dict(type='EpochBasedRunner', max_epochs=12)
checkpoint_config = dict(interval=12)
evaluation = dict(interval=12, metric='bbox')
