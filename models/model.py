import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class HairRootAttention(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super().__init__()

        # spatial attention
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, 1, 1),
            nn.Sigmoid()
        )

        # channel attention
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )

        # local enhancement (depthwise + pointwise)
        self.local_enhance = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
            nn.Conv2d(in_channels, in_channels, 1),
            nn.ReLU(inplace=True)
        )

        # learnable fusion weights
        self.fusion_weight = nn.Parameter(torch.tensor([0.5, 0.5]))

    def forward(self, x):
        spatial_weight = self.spatial_attn(x)      # [B, 1, H, W]
        channel_weight = self.channel_attn(x)      # [B, C, 1, 1]

        w_spatial = torch.sigmoid(self.fusion_weight[0])
        w_channel = torch.sigmoid(self.fusion_weight[1])
        w_sum = w_spatial + w_channel
        w_spatial = w_spatial / w_sum
        w_channel = w_channel / w_sum

        x_attended = (
            w_spatial * (x * spatial_weight) +
            w_channel * (x * channel_weight)
        )

        x_local = self.local_enhance(x_attended)
        return x + x_local



# ---------------------- HairRootBlock ---------------------- #

class HairRootBlockLite(nn.Module):
    """
    Lightweight attention block inserted into the decoder.
    Parallel spatial + channel attention with a learnable residual scale,
    initialized negative so the block starts close to identity.
    """
    def __init__(self, channels, init_res_scale=-2.0):
        super().__init__()
        self.attn = HairRootAttention(channels, reduction=8)
        # logit-space residual scale; sigmoid gives the mixing weight (~0.12 at init)
        self.res_scale = nn.Parameter(torch.tensor(init_res_scale, dtype=torch.float32))

    def forward(self, x):
        y = self.attn(x)
        alpha = torch.sigmoid(self.res_scale)
        return x + alpha * (y - x)


class ResNetHairNetBase(nn.Module):
    """
    Generic ResNet encoder + UNet-style decoder + HairRootBlock.

    backbone_name: "resnet50", "resnet101", etc.
    """
    def __init__(
        self,
        backbone_name: str = "resnet50",
        in_channels: int = 3,
        out_channels: int = 1,
        use_hair_modules: bool = True,
        hair_block_type: str = "lite",
        pretrained: bool = True,
    ):
        super().__init__()
        self.use_hair_modules = use_hair_modules
        self.hair_block_type = hair_block_type
        self.backbone_name = backbone_name

        # ---------------- Encoder: ResNet ---------------- #
        if not hasattr(models, backbone_name):
            raise ValueError(f"torchvision.models has no {backbone_name}")

        backbone = getattr(models, backbone_name)(pretrained=pretrained)

        if in_channels != 3:
            backbone.conv1 = nn.Conv2d(
                in_channels,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            )

        self.conv1 = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
        )                           # -> /2, 64
        self.maxpool = backbone.maxpool  # -> /4
        self.layer1 = backbone.layer1    # -> /4, 256
        self.layer2 = backbone.layer2    # -> /8, 512
        self.layer3 = backbone.layer3    # -> /16,1024
        self.layer4 = backbone.layer4    # -> /32,2048

        # ---------------- Decoder: UNet-style ---------------- #
        # /32 -> /16
        self.up4 = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(2048, 1024)

        # /16 -> /8
        self.up3 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(1024, 512)

        # /8 -> /4
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(512, 256)

        # /4 -> /2 (skip from conv1 /2)
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128 + 64, 128)  # concat conv1(64)

        # /2 -> /1
        self.up0 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec0 = DoubleConv(64, 64)

        # HairRootBlocks on the two finest decoder scales
        self.hair_block_d2 = HairRootBlockLite(128, init_res_scale=-2.0)  # 1/2
        self.hair_block_d1 = HairRootBlockLite(64, init_res_scale=-2.0)   # 1/1
        self._init_hair_modules_resnet()

        # Output head
        self.heatmap_head = nn.Conv2d(64, out_channels, kernel_size=1)

    def _init_hair_modules_resnet(self):
        """Initialize conv/BN weights for hair modules."""
        for m in [self.hair_block_d2, self.hair_block_d1]:
            for subm in m.modules():
                if isinstance(subm, nn.Conv2d):
                    nn.init.kaiming_normal_(
                        subm.weight, mode="fan_out", nonlinearity="relu"
                    )
                    if subm.bias is not None:
                        nn.init.constant_(subm.bias, 0)
                elif isinstance(subm, nn.BatchNorm2d):
                    nn.init.constant_(subm.weight, 1)
                    nn.init.constant_(subm.bias, 0)

    def forward(self, x):
        # ---- Encoder ----
        x0 = self.conv1(x)                 # /2,  64
        x1 = self.layer1(self.maxpool(x0)) # /4,  256
        x2 = self.layer2(x1)               # /8,  512
        x3 = self.layer3(x2)               # /16, 1024
        x4 = self.layer4(x3)               # /32, 2048

        # ---- Decoder ----
        d4 = self.up4(x4)                  # /16, 1024
        d4 = self.dec4(torch.cat([d4, x3], dim=1))  # 1024

        d3 = self.up3(d4)                  # /8,  512
        d3 = self.dec3(torch.cat([d3, x2], dim=1))  # 512

        d2 = self.up2(d3)                  # /4,  256
        d2 = self.dec2(torch.cat([d2, x1], dim=1))  # 256

        d1 = self.up1(d2)                  # /2,  128
        d1 = self.dec1(torch.cat([d1, x0], dim=1))  # 128
        if self.use_hair_modules:
            d1 = self.hair_block_d2(d1)    # Hair block at 1/2

        d0 = self.up0(d1)                  # /1,  64
        d0 = self.dec0(d0)                 # 64
        if self.use_hair_modules:
            d0 = self.hair_block_d1(d0)    # Hair block at 1/1

        # align to input resolution (handles odd-sized inputs)
        if d0.shape[-2:] != x.shape[-2:]:
            d0 = F.interpolate(d0, size=x.shape[-2:], mode="bilinear", align_corners=False)

        heatmap = torch.sigmoid(self.heatmap_head(d0))
        return heatmap

class ResNet50HairNet(ResNetHairNetBase):
    """
    ResNet-50 backbone variant.
    """
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        use_hair_modules: bool = True,
        hair_block_type: str = "lite",
        pretrained: bool = True,
    ):
        super().__init__(
            backbone_name="resnet50",
            in_channels=in_channels,
            out_channels=out_channels,
            use_hair_modules=use_hair_modules,
            hair_block_type=hair_block_type,
            pretrained=pretrained,
        )


class ResNet101HairNet(ResNetHairNetBase):
    """
    ResNet-101 backbone variant (same architecture as ResNet50HairNet, deeper encoder).
    """
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        use_hair_modules: bool = True,
        hair_block_type: str = "lite",
        pretrained: bool = True,
    ):
        super().__init__(
            backbone_name="resnet101",
            in_channels=in_channels,
            out_channels=out_channels,
            use_hair_modules=use_hair_modules,
            hair_block_type=hair_block_type,
            pretrained=pretrained,
        )

