import torch
import torch.nn as nn

from mmdet.models.builder import BACKBONES

from .repvit import RepVit1


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        mid_channels = max(1, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.fc(self.avg_pool(x))
        max_ = self.fc(self.max_pool(x))
        return self.sigmoid(avg + max_) * x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        max_, _ = x.max(dim=1, keepdim=True)
        attn = torch.cat([avg, max_], dim=1)
        return self.sigmoid(self.conv(attn)) * x


class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels, reduction)
        self.spatial_attn = SpatialAttention()

    def forward(self, x):
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


class RepVitCBAM(RepVit1):
    """RepViT detector backbone with CBAM on shallow stages.

    The original RepVit1 feature extraction order is kept unchanged. CBAM is
    only inserted after blocks in the first two stages, where tiny-object
    texture and location details are densest.
    """

    def __init__(self, cbam_stages=(0, 1), **kwargs):
        super().__init__(**kwargs)
        self.cbam_stages = set(cbam_stages)
        self.cbams = nn.ModuleDict({
            str(i): CBAM(dim)
            for i, dim in enumerate(self.embed_dim)
            if i in self.cbam_stages
        })

    def forward(self, x):
        feats = []
        out = []
        x = self.stem(x)
        for i in range(len(self.stages)):
            if i == 0:
                x = self.stages[i].downsample(x)
            else:
                downsample = self.stages[i].downsample
                x = downsample.pre_block(x)
                feats.append(x)
                x = downsample.spatial_downsample(x)
                x = downsample.channel_downsample(x)
                identity = x
                x = downsample.ffn(x)
                x = x + identity
                if str(i) in self.cbams:
                    x = self.cbams[str(i)](x)
                feats.append(x)

            for j in range(len(self.stages[i].blocks)):
                x = self.stages[i].blocks[j](x)
                if str(i) in self.cbams:
                    x = self.cbams[str(i)](x)
                feats.append(x)

        for i in self.out_indices:
            out.append(feats[i])

        return out


@BACKBONES.register_module()
def repvit_ldy3_cbam(pretrained=None, out_indices=[4, 10, 14, 16], **kwargs):
    model_args = dict(embed_dim=(64, 128, 256, 512), depth=(4, 4, 2, 1))
    return RepVitCBAM(
        pretrained=pretrained,
        out_indices=out_indices,
        **dict(model_args, **kwargs))
