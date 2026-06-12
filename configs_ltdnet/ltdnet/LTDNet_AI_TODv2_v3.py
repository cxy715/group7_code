# Same experiment as LTDNet_AI_TODv2_v2.py, but with a portable pretrained path.
#
# Use this to check whether the large AP drop is partly caused by the broken
# absolute path in LTDNet_AI_TODv2_v2.py:
#   D:\VSCODE\ltdnetproject\...  does not exist in this workspace.

custom_imports = dict(
    imports=['mmdet.models.dense_heads.ltdnet_head_v2'],
    allow_failed_imports=False)

_base_ = ['./LTDNet_AI_TODv2_v2.py']

pretrained_path = './pretrained_checkpoints/checkpoint-299.pth.tar'

model = dict(
    backbone=dict(pretrained=pretrained_path))
