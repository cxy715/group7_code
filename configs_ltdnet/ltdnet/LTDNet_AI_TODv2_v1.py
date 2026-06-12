custom_imports = dict(imports=["mmdet"], allow_failed_imports=False)

# ============================================================================
# LTDNet — Optimized Config (AI-TODv2)
# Applies 4 strategies from the research proposal:
#   1. GhostConv in classification branch   (Strategy 1: operator replacement)
#   2. Asymmetric decoupled head            (Strategy 2: branch decoupling)
#   3. RepConv in regression branch         (Strategy 3: re-parameterization)
#   4. Knowledge distillation (optional)    (Strategy 4: performance recovery)
#
# Usage:
#   # Training (all 4 strategies active):
#   python tools/train.py configs_ltdnet/ltdnet/LTDNet_AI_TODv2_optimized.py
#
#   # After training — fuse RepConv branches before inference:
#   model.bbox_head.switch_to_deploy()
#
#   # To enable distillation, set distill_loss_weight > 0 and supply teacher.
# ============================================================================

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
        # ----------------------------------------------------------------
        # Use optimized head instead of the original FCOSHead
        # ----------------------------------------------------------------
        type='LTDNetHead',
        norm_cfg=None,
        num_classes=8,
        in_channels=96,
        stacked_convs=2,
        feat_channels=96,
        strides=[4, 8, 16, 32],
        regress_ranges=((-1, 64), (64, 128), (128, 256), (256, 1e8)),
        norm_on_bbox=True,
        centerness_on_reg=True,
        center_sampling=True,
        conv_bias=True,

        # ----------------------------------------------------------------
        # Strategy 1 + 2: GhostConv in cls, standard+DCN in reg (asymmetric)
        # ----------------------------------------------------------------
        use_ghost_cls=True,        # cls branch uses GhostConv (~50% FLOPs)
        dcn_on_last_conv=True,     # reg branch: DCN on last conv only

        # ----------------------------------------------------------------
        # Strategy 3: RepConv multi-branch (training) → fused (inference)
        # Set deploy=True when exporting or running inference only
        # ----------------------------------------------------------------
        use_repconv_reg=True,
        deploy=False,              # change to True for inference/export

        # ----------------------------------------------------------------
        # Strategy 4: Knowledge Distillation (disabled by default)
        # Enable when accuracy drops unacceptably after lightweighting.
        # Set distill_loss_weight > 0 and pass teacher features to loss().
        # ----------------------------------------------------------------
        distill_loss_weight=0.0,   # e.g. 0.5 to enable
        teacher_channels=96,

        # ----------------------------------------------------------------
        # Standard FCOS losses (unchanged)
        # ----------------------------------------------------------------
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='DIoULoss', loss_weight=1.0),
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

# Optimizer (unchanged from baseline)
optimizer = dict(
    lr=0.001, paramwise_cfg=dict(bias_lr_mult=2., bias_decay_mult=0.))
optimizer_config = dict(
    _delete_=True, grad_clip=dict(max_norm=35, norm_type=2))

# LR schedule (unchanged)
lr_config = dict(
    policy='step',
    warmup='constant',
    warmup_iters=10000,
    warmup_ratio=1.0 / 3,
    step=[24, 33])
runner = dict(type='EpochBasedRunner', max_epochs=36)
checkpoint_config = dict(interval=36)
evaluation = dict(interval=36, metric='bbox')
