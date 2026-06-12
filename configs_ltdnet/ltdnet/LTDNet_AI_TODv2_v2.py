# ============================================================================
# LTDNet V2 — Optimized Config (AI-TODv2)
# Three new optimization strategies applied to the detection head:
#
#   Strategy 5: ECA Channel Attention (near-zero cost, improves small-obj focus)
#   Strategy 6: QFL replaces FocalLoss + centerness (saves 1 conv, better calibration)
#   Strategy 7: Shared Tower + Task Adapters (halves tower FLOPs, keeps specialization)
# ============================================================================
custom_imports = dict(
    imports=['mmdet.models.dense_heads.ltdnet_head_v2'],
    allow_failed_imports=False
)
# =
_base_ = [
    '../_base_/datasets/aitodv2_detection.py',
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]
pretrained_path = './pretrained_checkpoints/checkpoint-299.pth.tar'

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
        start_level=0,
        add_extra_convs=False,
        num_outs=4,
        relu_before_extra_convs=True),
    bbox_head=dict(
        type='LTDNetHeadV2',
        norm_cfg=None,
        num_classes=8,
        in_channels=96,
        stacked_convs=2,
        feat_channels=96,
        strides=[4, 8, 16, 32],
        regress_ranges=((-1, 64), (64, 128), (128, 256), (256, 1e8)),
        norm_on_bbox=True,
        centerness_on_reg=True,   # kept for API compat; ignored when use_qfl=True
        center_sampling=True,
        conv_bias=True,
        dcn_on_last_conv=True,

        # ---- Strategy 5: ECA channel attention in each tower conv ----
        use_eca=True,

        # ---- Strategy 6: QFL replaces FocalLoss + centerness branch ----
        use_qfl=True,
        qfl_beta=2.0,

        # ---- Strategy 7: Shared tower + task adapters ----
        use_shared_tower=True,
        adapter_reduction=4,      # SE bottleneck: 96 -> 24 -> 96

        # Keep standard bbox loss
        loss_bbox=dict(type='DIoULoss', loss_weight=1.0),

        # loss_cls is overridden by QFL internally, but keep for API compat
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_centerness=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0)),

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

optimizer = dict(
    lr=0.001, paramwise_cfg=dict(bias_lr_mult=2., bias_decay_mult=0.))
optimizer_config = dict(
    _delete_=True, grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(
    policy='step',
    warmup='constant',
    warmup_iters=10000,
    warmup_ratio=1.0 / 3,
    step=[24, 33])
runner = dict(type='EpochBasedRunner', max_epochs=36)
checkpoint_config = dict(interval=36)
evaluation = dict(interval=36, metric='bbox')
