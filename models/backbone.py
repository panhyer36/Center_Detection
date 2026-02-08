"""Backbone 模組 - ResNet 系列"""
import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, ResNet18_Weights, ResNet34_Weights
from typing import List


class ResNetBackbone(nn.Module):
    """通用 ResNet Backbone（單通道輸入，支援 ResNet18/34）"""

    def __init__(self, arch: str = "resnet18", pretrained: bool = True):
        """
        初始化 Backbone

        Args:
            arch: 架構類型 ("resnet18" 或 "resnet34")
            pretrained: 是否使用預訓練權重
        """
        super().__init__()

        # 載入預訓練模型
        if arch == "resnet18":
            if pretrained:
                base_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            else:
                base_model = resnet18(weights=None)
        elif arch == "resnet34":
            if pretrained:
                base_model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
            else:
                base_model = resnet34(weights=None)
        else:
            raise ValueError(f"Unknown architecture: {arch}")

        # 修改第一層：從 3 通道改為 1 通道
        old_conv1 = base_model.conv1
        self.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

        # 初始化：使用預訓練權重的平均值
        if pretrained:
            with torch.no_grad():
                self.conv1.weight = nn.Parameter(
                    old_conv1.weight.mean(dim=1, keepdim=True)
                )

        # 複製其他層
        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool

        self.layer1 = base_model.layer1  # 64 channels, 1/4
        self.layer2 = base_model.layer2  # 128 channels, 1/8
        self.layer3 = base_model.layer3  # 256 channels, 1/16
        self.layer4 = base_model.layer4  # 512 channels, 1/32

        # 輸出通道數
        self.out_channels = [64, 128, 256, 512]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        前向傳播

        Args:
            x: 輸入張量 (B, 1, H, W)

        Returns:
            List[torch.Tensor]: 多尺度特徵列表
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c1 = self.layer1(x)  # (B, 64, H/4, W/4)
        c2 = self.layer2(c1)  # (B, 128, H/8, W/8)
        c3 = self.layer3(c2)  # (B, 256, H/16, W/16)
        c4 = self.layer4(c3)  # (B, 512, H/32, W/32)

        return [c1, c2, c3, c4]


# 向後兼容別名
class ResNet18Backbone(ResNetBackbone):
    """ResNet18 Backbone（向後兼容）"""

    def __init__(self, pretrained: bool = True):
        super().__init__(arch="resnet18", pretrained=pretrained)


class LightweightBackbone(nn.Module):
    """輕量級 Backbone（適合小數據集）"""

    def __init__(self, in_channels: int = 1):
        super().__init__()

        # 簡單的卷積網絡
        self.conv1 = self._make_layer(in_channels, 32, stride=2)
        self.conv2 = self._make_layer(32, 64, stride=2)
        self.conv3 = self._make_layer(64, 128, stride=2)
        self.conv4 = self._make_layer(128, 256, stride=2)

        self.out_channels = [32, 64, 128, 256]

    def _make_layer(
        self, in_ch: int, out_ch: int, stride: int = 1
    ) -> nn.Sequential:
        """建立卷積層"""
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c1 = self.conv1(x)  # (B, 32, H/2, W/2)
        c2 = self.conv2(c1)  # (B, 64, H/4, W/4)
        c3 = self.conv3(c2)  # (B, 128, H/8, W/8)
        c4 = self.conv4(c3)  # (B, 256, H/16, W/16)

        return [c1, c2, c3, c4]
