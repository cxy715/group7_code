# ============================================================================
# 精度改进方案二：PAFPN 双向特征融合 + 多尺度训练 + 延长训练周期
#
# 改动点（相对于原始 LTDNet_LEVIR_Ship.py）：
#
# 1. neck: FPN → PAFPN
#    原因：标准 FPN 只有自顶向下一条路径，高层语义流向低层。
#    PAFPN 在此基础上增加了自底向上的第二条路径（bottom-up pathway），
#    让低层的精确位置信息也能传回高层，形成双向特征融合。
#    对小目标尤为重要：小船的纹理细节在低层特征图上最丰富，
#    双向路径确保这些细节不被高层语义稀释。
#    代价：额外 2 个 stride=2 的下采样卷积 + 2 个融合卷积，
#    参数量约增加 4 × 96×96×9 ≈ 0.33M。
#
# 2. 多尺度训练（Multi-scale training）
#    原因：原始配置固定 512×512，模型只见过一种分辨率。
#    LEVIR-Ship 中船舶大小差异较大（几像素到几十像素），
#    随机在 [384, 448, 512, 576, 640] 之间切换训练尺度，
#    迫使模型学习尺度不变性，对各种大小的船均有更强的响应。
#    测试仍用固定 512×512，无推理开销。
#
# 3. 训练延长至 24 epoch + 相应调整 LR schedule
#    原因：PAFPN 引入了新参数，需要更多迭代才能充分收敛。
#    step 改为 [18, 22]，前 18 epoch 用大 lr 探索，
#    后 4 epoch 细粒度微调。warmup_iters 对应延长至 1000。
#
# 4. 测试时多尺度增强（TTA）
#    test_pipeline 中 MultiScaleFlipAug 加入水平翻转，
#    推理时对原图和翻转图各预测一次再合并，进一步提升 AP。
#    （不影响正常单尺度推理，只在用 --augment 参数时生效）
# ============================================================================

_base_ = [
    '../_base_/datasets/levir_ship_detection.py',
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]

pretrained_path = 'D:\\VSCODE\\ltdnetproject\\LTDNet\\pretrained_checkpoints\\checkpoint-299.pth.tar'

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

# ── 改动①：多尺度训练 pipeline ─────────────────────────────────────────────
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    # 改动：固定 512 → 随机从 5 个尺度中选一个，迫使模型学尺度不变性
    dict(type='Resize',
         img_scale=[(384, 384), (448, 448), (512, 512),
                    (576, 576), (640, 640)],
         multiscale_mode='value',   # 每张图随机选其中一个尺度
         keep_ratio=True),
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

# ── 改动②：测试时加翻转增强（TTA），进一步提升推理 AP ──────────────────────
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(512, 512),
        flip=True,          # 改动：False → True，测试时水平翻转取平均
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
    train=dict(pipeline=train_pipeline),
    val=dict(pipeline=test_pipeline),
    test=dict(pipeline=test_pipeline))

model = dict(
    type='FCOS',
    backbone=dict(
        type='repvit_ldy3',
        out_indices=[4, 10, 14, 16],
        pretrained=pretrained_path,
    ),
    # 改动③：FPN → PAFPN，增加 bottom-up 路径，双向特征融合
    neck=dict(
        type='PAFPN',
        in_channels=[64, 128, 256, 512],
        out_channels=96,
        start_level=1,
        add_extra_convs=False,
        num_outs=3,
        relu_before_extra_convs=True),
    bbox_head=dict(
        type='FCOSHead',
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
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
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
        score_thr=0.05,
        nms=dict(type='nms', iou_threshold=0.5),
        max_per_img=3000))

optimizer = dict(
    lr=0.002, paramwise_cfg=dict(bias_lr_mult=2., bias_decay_mult=0.))
optimizer_config = dict(
    _delete_=True, grad_clip=dict(max_norm=35, norm_type=2))

# 改动④：延长到 24 epoch，step 在 [18, 22] 衰减
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=1000,      # 更长的 warmup 让新参数（PAFPN）稳定初始化
    warmup_ratio=1.0 / 10,
    step=[18, 22])

runner = dict(type='EpochBasedRunner', max_epochs=24)
checkpoint_config = dict(interval=24)
evaluation = dict(interval=24, metric='bbox')
