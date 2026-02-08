"""Center Detection 完整模型"""
import torch
import torch.nn as nn
from typing import Optional

from .backbone import ResNetBackbone, ResNet18Backbone, LightweightBackbone
from .head import HeatmapHead, FPNHead


class CenterDetectionNet(nn.Module):
    """中心點檢測網絡"""

    def __init__(
        self,
        backbone: str = "resnet18",
        num_landmarks: int = 5,
        pretrained: bool = True,
        use_fpn: bool = False,
        output_stride: int = 2,  # 輸出步幅：2=128x128, 4=64x64
    ):
        """
        初始化模型

        Args:
            backbone: Backbone 類型 ("resnet18", "resnet34" 或 "lightweight")
            num_landmarks: 標記點數量（L1-L5）
            pretrained: 是否使用預訓練權重
            use_fpn: 是否使用 FPN 風格的預測頭
            output_stride: 輸出步幅（2=H/2, 4=H/4）
        """
        super().__init__()

        self.num_landmarks = num_landmarks

        # 選擇 Backbone
        if backbone in ["resnet18", "resnet34"]:
            self.backbone = ResNetBackbone(arch=backbone, pretrained=pretrained)
        elif backbone == "lightweight":
            self.backbone = LightweightBackbone(in_channels=1)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # 選擇預測頭
        if use_fpn:
            self.head = FPNHead(
                in_channels_list=self.backbone.out_channels,
                num_landmarks=num_landmarks,
            )
        else:
            self.head = HeatmapHead(
                in_channels=self.backbone.out_channels[-1],
                num_landmarks=num_landmarks,
                output_stride=output_stride,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向傳播

        Args:
            x: (B, 1, H, W) 輸入圖像

        Returns:
            torch.Tensor: (B, num_landmarks, H/4, W/4) 預測 heatmaps
        """
        features = self.backbone(x)
        heatmaps = self.head(features)
        return heatmaps

    def get_landmarks(
        self,
        heatmaps: torch.Tensor,
        method: str = "weighted",
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """
        從 heatmaps 解碼得到標記點座標

        Args:
            heatmaps: (B, N, H, W) 預測的 heatmaps
            method: 解碼方法 ("argmax" 或 "weighted")
            threshold: 加權平均的閾值

        Returns:
            torch.Tensor: (B, N, 2) 座標 (x, y)，在 heatmap 座標系下
        """
        B, N, H, W = heatmaps.shape
        device = heatmaps.device

        coords = torch.zeros((B, N, 2), device=device)

        for b in range(B):
            for n in range(N):
                hm = heatmaps[b, n]  # (H, W)

                if method == "argmax":
                    flat_idx = hm.argmax()
                    y = flat_idx // W
                    x = flat_idx % W
                    coords[b, n, 0] = x.float()
                    coords[b, n, 1] = y.float()
                else:  # weighted
                    max_val = hm.max()
                    if max_val > 0:
                        mask = hm > threshold * max_val

                        if mask.sum() > 0:
                            # 建立座標網格
                            yy, xx = torch.meshgrid(
                                torch.arange(H, device=device, dtype=torch.float32),
                                torch.arange(W, device=device, dtype=torch.float32),
                                indexing="ij",
                            )

                            weights = hm[mask]
                            x = (xx[mask] * weights).sum() / weights.sum()
                            y = (yy[mask] * weights).sum() / weights.sum()

                            coords[b, n, 0] = x
                            coords[b, n, 1] = y
                        else:
                            # 回退到 argmax
                            flat_idx = hm.argmax()
                            coords[b, n, 0] = (flat_idx % W).float()
                            coords[b, n, 1] = (flat_idx // W).float()

        return coords


def build_model(config) -> CenterDetectionNet:
    """
    根據配置建立模型

    Args:
        config: 配置對象

    Returns:
        CenterDetectionNet: 模型實例
    """
    # 計算 output_stride：input_size / heatmap_size
    output_stride = config.input_size[0] // config.heatmap_size[0]

    model = CenterDetectionNet(
        backbone=config.backbone,
        num_landmarks=config.num_landmarks,
        pretrained=config.pretrained,
        use_fpn=False,
        output_stride=output_stride,
    )
    return model
