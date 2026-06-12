# Small-object accuracy variant for AI-TODv2.
#
# Goal:
# - Keep the original LTDNet backbone/FPN capacity.
# - Only replace the FCOS head target design with a tiny-object-friendly head.
# - Use Soft-NMS to reduce missed detections in dense tiny-object scenes.
#
# This is a conservative accuracy-first experiment. It avoids QFL/removing
# centerness, because centerness is often useful for tiny-object FCOS scoring.

custom_imports = dict(
    imports=['mmdet.models.dense_heads.fcos_head_small'],
    allow_failed_imports=False)

_base_ = [
    '../_base_/datasets/aitodv2_detection.py',
    '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py'
]

pretrained_path = './pretrained_checkpoints/checkpoint-299.pth.tar'

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', img_scale=(800, 800), keep_ratio=True),
    dict(
        type='RandomFlip',
        flip_ratio=[0.25, 0.25],
        direction=['horizontal', 'vertical']),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=24,
        contrast_range=(0.8, 1.2),
        saturation_range=(0.8, 1.2),
        hue_delta=8),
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
        pretrained=pretrained_path),
    neck=dict(
        type='FPN',
        in_channels=[64, 128, 256, 512],
        out_channels=96,
        start_level=0,
        add_extra_convs=False,
        num_outs=4,
        relu_before_extra_convs=True),
    bbox_head=dict(
        type='FCOSHeadSmall',
        norm_cfg=None,
        num_classes=8,
        in_channels=96,
        stacked_convs=2,
        feat_channels=96,
        strides=[4, 8, 16, 32],
        regress_ranges=((-1, 64), (64, 128), (128, 256), (256, 1e8)),
        norm_on_bbox=True,
        centerness_on_reg=True,
        dcn_on_last_conv=True,
        center_sampling=True,
        conv_bias=True,
        use_gaussian_centerness=True,
        gaussian_centerness_alpha=2.0,
        use_adaptive_radius=True,
        center_sample_radius=1.5,
        center_sample_radius_max=3.0,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.35,
            loss_weight=1.0),
        loss_bbox=dict(type='DIoULoss', loss_weight=1.0),
        loss_centerness=dict(
            type='CrossEntropyLoss',
            use_sigmoid=True,
            loss_weight=1.0)),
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
        score_thr=0.03,
        nms=dict(
            type='soft_nms',
            iou_threshold=0.5,
            sigma=0.5,
            min_score=0.001,
            method='gaussian'),
        max_per_img=3000))

optimizer = dict(
    lr=0.001,
    paramwise_cfg=dict(bias_lr_mult=2., bias_decay_mult=0.))
optimizer_config = dict(
    _delete_=True,
    grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(
    policy='step',
    warmup='constant',
    warmup_iters=10000,
    warmup_ratio=1.0 / 3,
    step=[24, 33])
runner = dict(type='EpochBasedRunner', max_epochs=36)
checkpoint_config = dict(interval=36)
evaluation = dict(interval=36, metric='bbox')
