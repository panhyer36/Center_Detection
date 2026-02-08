"""Heatmap 預測頭模組"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class UpsampleBlock(nn.Module):
    """上採樣模塊"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale_factor: int = 2,
    ):
        super().__init__()

        self.upsample = nn.Upsample(
            scale_factor=scale_factor, mode="bilinear", align_corners=True
        )
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = self.conv(x)
        return x


class HeatmapHead(nn.Module):
    """Heatmap 預測頭"""

    def __init__(
        self,
        in_channels: int,
        num_landmarks: int = 5,
        hidden_channels: int = 256,
        output_stride: int = 2,  # 輸出步幅：2 表示 H/2, 4 表示 H/4
    ):
        """
        初始化預測頭

        Args:
            in_channels: 輸入通道數（來自 backbone 最後一層）
            num_landmarks: 標記點數量（L1-L5）
            hidden_channels: 隱藏層通道數
            output_stride: 輸出步幅（2=128x128, 4=64x64）
        """
        super().__init__()

        self.num_landmarks = num_landmarks
        self.output_stride = output_stride

        # 上採樣路徑（從 1/32 到目標尺寸）
        self.up1 = UpsampleBlock(in_channels, hidden_channels)  # 1/16
        self.up2 = UpsampleBlock(hidden_channels, hidden_channels // 2)  # 1/8
        self.up3 = UpsampleBlock(hidden_channels // 2, hidden_channels // 4)  # 1/4

        # 如果需要輸出 1/2，添加第四個上採樣層
        if output_stride == 2:
            self.up4 = UpsampleBlock(hidden_channels // 4, hidden_channels // 4)  # 1/2
            final_in_channels = hidden_channels // 4
        else:
            self.up4 = None
            final_in_channels = hidden_channels // 4

        # 最終預測層
        self.final_conv = nn.Conv2d(
            final_in_channels, num_landmarks, kernel_size=1
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        前向傳播

        Args:
            features: Backbone 輸出的多尺度特徵列表

        Returns:
            torch.Tensor: (B, num_landmarks, H/stride, W/stride) heatmaps
        """
        # 只使用最後一層特徵
        x = features[-1]  # (B, C, H/32, W/32)

        x = self.up1(x)  # (B, 256, H/16, W/16)
        x = self.up2(x)  # (B, 128, H/8, W/8)
        x = self.up3(x)  # (B, 64, H/4, W/4)

        if self.up4 is not None:
            x = self.up4(x)  # (B, 64, H/2, W/2)

        # 預測 heatmaps
        heatmaps = self.final_conv(x)

        # Sigmoid 將輸出限制在 [0, 1]
        heatmaps = torch.sigmoid(heatmaps)

        return heatmaps


class FPNHead(nn.Module):
    """FPN 風格的預測頭（使用多尺度特徵）"""

    def __init__(
        self,
        in_channels_list: List[int],
        num_landmarks: int = 5,
        hidden_channels: int = 256,
    ):
        """
        初始化 FPN 預測頭

        Args:
            in_channels_list: 各層輸入通道數列表
            num_landmarks: 標記點數量
            hidden_channels: 隱藏層通道數
        """
        super().__init__()

        self.num_landmarks = num_landmarks

        # 側邊連接（1x1 卷積）
        self.lateral_convs = nn.ModuleList(
            [
                nn.Conv2d(in_ch, hidden_channels, 1)
                for in_ch in in_channels_list
            ]
        )

        # 融合卷積
        self.fpn_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
                    nn.BatchNorm2d(hidden_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in in_channels_list
            ]
        )

        # 最終預測
        self.final_conv = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, 3, padding=1),
            nn.BatchNorm2d(hidden_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels // 2, num_landmarks, 1),
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        前向傳播

        Args:
            features: 多尺度特徵列表 [c1, c2, c3, c4]

        Returns:
            torch.Tensor: (B, num_landmarks, H/4, W/4) heatmaps
        """
        # 側邊連接
        laterals = [
            lateral_conv(feat)
            for lateral_conv, feat in zip(self.lateral_convs, features)
        ]

        # 自頂向下融合
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[-2:],
                mode="bilinear",
                align_corners=True,
            )

        # FPN 卷積
        fpn_outs = [
            fpn_conv(lateral)
            for fpn_conv, lateral in zip(self.fpn_convs, laterals)
        ]

        # 使用最大的特徵圖
        out = fpn_outs[0]  # (B, hidden, H/4, W/4)

        # 預測
        heatmaps = self.final_conv(out)
        heatmaps = torch.sigmoid(heatmaps)

        return heatmaps
