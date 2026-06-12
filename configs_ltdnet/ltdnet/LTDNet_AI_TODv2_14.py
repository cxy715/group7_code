# AI-TODv2 accuracy variant transferred from LTDNet_LEVIR_Ship_acc14.
#
# Motivation:
# - LEVIR acc14 gained mainly from larger input resolution and localization-
#   oriented training settings.
# - AI-TODv2 baseline already uses 800x800, so this config uses 960x960
#   instead of blindly copying LEVIR's 640x640.
# - Keep the small-object head that has already improved AI-TODv2.
#
# Main changes vs LTDNet_AI_TODv2_acc_smallobj_head.py:
# 1. Resize 800 -> 960 for denser tiny-object features.
# 2. Add RandomCrop before Resize to improve local object scale diversity.
# 3. Transfer acc14 loss/score settings:
#    Focal gamma 1.5, alpha 0.35, DIoU loss_weight 1.5,
#    center_sample_radius 2.0, Soft-NMS, score_thr 0.03.
# 4. Scale FCOS regress ranges by 960 / 800 = 1.2.
# 5. samples_per_gpu=1 to reduce OOM risk.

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
    dict(
        type='RandomCrop',
        crop_type='relative_range',
        crop_size=(0.5, 1.0),
        allow_negative_crop=False),
    dict(type='Resize', img_scale=(960, 960), keep_ratio=True),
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

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(960, 960),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(pipeline=train_pipeline),
    val=dict(pipeline=test_pipeline),
    test=dict(pipeline=test_pipeline))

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
        regress_ranges=((-1, 80), (80, 160), (160, 320), (320, 1e8)),
        norm_on_bbox=True,
        centerness_on_reg=True,
        dcn_on_last_conv=True,
        center_sampling=True,
        center_sample_radius=2.0,
        conv_bias=True,
        use_gaussian_centerness=True,
        gaussian_centerness_alpha=2.0,
        use_adaptive_radius=True,
        center_sample_radius_max=3.5,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=1.5,
            alpha=0.35,
            loss_weight=1.0),
        loss_bbox=dict(type='DIoULoss', loss_weight=1.5),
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

# Original AI-TODv2 uses lr=0.001 at samples_per_gpu=2. This config uses
# samples_per_gpu=1, so halve the LR to keep the per-sample update stable.
optimizer = dict(
    lr=0.0005,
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
