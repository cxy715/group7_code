# ============================================================================
# LTDNet 精简版：backbone 通道削减 + neck/head 收窄
#
# 相对于原始 LTDNet_LEVIR_Ship.py 的改动：
# 1. Backbone: repvit_ldy3 → repvit_ldy4
#    embed_dim: (64,128,256,512) → (48,96,192,384)，通道数减少 25%
#    参数量约 3.2M → 1.8M（减少约 44%）
#    FLOPs 减少约 44%
#
# 2. Neck FPN: out_channels 96 → 64
#    参数量约 0.5M → 0.2M
#
# 3. Head FCOSHead: feat_channels 96 → 64
#    参数量约 0.9M → 0.4M
#
# 总参数量预计：~4.6M → ~2.4M（减少约 48%）
# 总 FLOPs 预计减少约 50%
#
# 注意：repvit_ldy4 的通道维度与 checkpoint-299.pth.tar（ldy3）完全不匹配，
# init_weights 会自动跳过所有 shape 不匹配的 key，等效于从零训练。
# 如果精度不满意，建议：先训练 ldy3 → 再用知识蒸馏迁移到 ldy4
# ============================================================================

_base_ = [
    '../_base_/datasets/levir_ship_detection.py',
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]

pretrained_path = 'LTDNet\\pretrained_checkpoints\\checkpoint-299.pth.tar'
# model settings
model = dict(
    type='FCOS',
    backbone=dict(
        type='repvit_ldy4',
        out_indices=[4, 10, 14, 16],
        pretrained=pretrained_path,
    ),
    neck=dict(
        type='FPN',
        in_channels=[48, 96, 192, 384],
        out_channels=64,           # 原 96 → 64
        start_level=1,
        add_extra_convs=False,
        num_outs=3,
        relu_before_extra_convs=True),
    bbox_head=dict(
        type='FCOSHead',
        norm_cfg=None,
        num_classes=1,
        in_channels=64,            # 原 96 → 64
        stacked_convs=2,
        feat_channels=64,          # 原 96 → 64
        strides=[8, 16, 32],
        regress_ranges=((-1, 64), (64, 128), (128, 1e8)),
        norm_on_bbox=True,
        centerness_on_reg=True,
        dcn_on_last_conv=True,
        center_sampling=True,
        conv_bias=True,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='DIoULoss', loss_weight=1.0),
        loss_centerness=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0)),
    # training and testing settings
    train_cfg=dict(
        assigner=dict(
            type='MaxIoUAssigner',
            pos_iou_thr=0.5,
            neg_iou_thr=0.4,
            min_pos_iou=0,
            ignore_iof_thr=-1),
        allowed_border=-1,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        nms_pre=3000,
        min_bbox_size=0,
        score_thr=0.05,
        nms=dict(type='nms', iou_threshold=0.5),
        max_per_img=3000))
# optimizer
optimizer = dict(
    lr=0.002, paramwise_cfg=dict(bias_lr_mult=2., bias_decay_mult=0.))
optimizer_config = dict(
    _delete_=True, grad_clip=dict(max_norm=35, norm_type=2))
# learning policy
lr_config = dict(
    policy='step',
    warmup='constant',
    warmup_iters=500,
    warmup_ratio=1.0 / 3,
    step=[8, 11])
runner = dict(type='EpochBasedRunner', max_epochs=12)
