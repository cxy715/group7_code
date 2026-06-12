_base_ = [
    '../_base_/datasets/aitodv2_detection.py',
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]

# 下载地址:
# https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth
pretrained_path = './pretrained_checkpoints/swin_tiny_fixed2.pth'# model settings
model = dict(
    type='FCOS',
    backbone=dict(
        type='SwinTransformer',
        # Swin-T 基础参数
        embed_dims=96,
        depths=[2, 2, 6, 2],           # 4个stage的block数量
        num_heads=[3, 6, 12, 24],       # 4个stage的注意力头数
        window_size=7,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.2,             # 随机深度，可适当调小如0.1
        patch_norm=True,
        out_indices=(0, 1, 2, 3),       # 输出全部4个stage特征图
        with_cp=False,                  # 显存不足时可改为True（gradient checkpointing）
        # 预训练权重
        convert_weights=True,
        init_cfg=dict(
            type='Pretrained',
            checkpoint='./pretrained_checkpoints/swin_tiny_fixed2.pth'
),
    ),
    neck=dict(
        type='FPN',
        # !! 核心改动：Swin-T四个stage输出通道为 [96, 192, 384, 768]
        # 原RepViT-TD为 [64, 128, 256, 512]
        in_channels=[96, 192, 384, 768],
        out_channels=96,
        start_level=0,
        add_extra_convs=False,
        num_outs=4,
        relu_before_extra_convs=True),
    bbox_head=dict(
        type='FCOSHead',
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
# Swin建议使用AdamW，比原来的SGD效果更好
optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=0.0001,                          # Swin推荐初始lr为1e-4
    weight_decay=0.05,
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'relative_position_bias_table': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.)
        }
    )
)
optimizer_config = dict(
    _delete_=True, grad_clip=dict(max_norm=35, norm_type=2))

# learning policy
lr_config = dict(
    policy='step',
    warmup='linear',                    # Swin用linear warmup效果更稳
    warmup_iters=1000,
    warmup_ratio=0.001,
    step=[24, 33])

runner = dict(type='EpochBasedRunner', max_epochs=36)
checkpoint_config = dict(interval=36)
evaluation = dict(interval=36, metric='bbox')
