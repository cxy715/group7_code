# ============================================================================
# 精度改进方案一：更强的样本分配策略 + 损失函数升级 + 数据增强
#
# 改动点（相对于原始 LTDNet_LEVIR_Ship.py）：
#
# 1. train_cfg.assigner: MaxIoUAssigner → ATSSAssigner (topk=9)
#    原因：MaxIoU 用固定 IoU 阈值划分正负样本，对极小目标极不稳定——
#    一个 8×8 的小船目标稍微偏移几像素，IoU 就从 0.5 降到 0.3，
#    直接被归为负样本。ATSS 改用自适应统计阈值（均值+标准差），
#    在每个 FPN 层级选最近的 k=9 个候选点，阈值随 batch 动态变化，
#    对小目标正样本的召回率显著提升。
#
# 2. loss_bbox: DIoULoss → CIoULoss
#    原因：DIoU 在 IoU + 中心距离的基础上，CIoU 额外加入长宽比
#    一致性惩罚项 v，对船舶这种细长目标（高宽比差异大）的回归
#    收敛更快，定位精度更高。计算开销几乎相同。
#
# 3. 训练 pipeline 新增数据增强：
#    - PhotoMetricDistortion：随机亮度/对比度/饱和度/色调扰动
#      LEVIR-Ship 包含白天/夜晚/雾天等多种光照条件，颜色增强
#      能显著提升跨场景泛化能力
#    - RandomFlip 新增垂直翻转（direction=['horizontal','vertical']）
#      遥感图像无固定方向，垂直翻转是免费的翻倍数据
#
# 4. cosine 学习率替代 step decay
#    原因：12 epoch 训练较短，cosine 退火在后期能更平滑地收敛，
#    避免 step 在第8/11 epoch 骤降时跳过局部最优点
# ============================================================================

_base_ = [
    '../_base_/datasets/levir_ship_detection.py',
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]

pretrained_path = 'D:\\VSCODE\\ltdnetproject\\LTDNet\\pretrained_checkpoints\\checkpoint-299.pth.tar'

# ── 训练数据增强（相对原始增加了颜色扰动和垂直翻转） ───────────────────────
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', img_scale=(512, 512), keep_ratio=True),
    # 改动①：双向翻转，遥感图像无固定方向，垂直翻转是免费数据增强
    dict(type='RandomFlip',
         flip_ratio=[0.25, 0.25],
         direction=['horizontal', 'vertical']),
    # 改动②：颜色扰动，应对 LEVIR-Ship 多种光照/天气场景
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
        # 改动③：DIoU → CIoU，额外的长宽比一致性约束提升细长目标定位精度
        loss_bbox=dict(type='CIoULoss', loss_weight=1.0),
        loss_centerness=dict(
            type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0)),
    train_cfg=dict(
        # 改动④：MaxIoUAssigner → ATSSAssigner
        # topk=9 表示每个 FPN 层级为每个 gt 选 9 个最近候选点
        # 阈值自适应 = mean(IoU) + std(IoU)，对小目标更稳定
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

# 改动⑤：step decay → cosine annealing，12 epoch 短训练下更平滑收敛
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
