# AI-TODv2 combined accuracy experiment.
#
# Compared with LTDNet_AI_TODv2_acc14_transfer.py, this config only changes
# the backbone from repvit_ldy3 to repvit_ldy3_cbam.
#
# Core idea:
# - keep acc14_transfer's local scale enhancement and small-object FCOS head;
# - add CBAM attention to the first two RepViT stages to strengthen shallow
#   texture/location responses for tiny objects.

custom_imports = dict(
    imports=[
        'mmdet.models.dense_heads.fcos_head_small',
        'mmdet.models.backbones.repvit_cbam',
    ],
    allow_failed_imports=False)

_base_ = ['./LTDNet_AI_TODv2_14.py']

model = dict(
    backbone=dict(
        type='repvit_ldy3_cbam'))
