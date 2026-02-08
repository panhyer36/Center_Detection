"""模型測試"""
import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.backbone import ResNet18Backbone, LightweightBackbone
from models.head import HeatmapHead, FPNHead
from models.center_net import CenterDetectionNet, build_model
from config.config import Config
from utils.device import get_device


class TestBackbone:
    """Backbone 測試類"""

    def test_resnet18_output_shape(self):
        """測試 ResNet18 輸出形狀"""
        backbone = ResNet18Backbone(pretrained=False)
        x = torch.randn(2, 1, 256, 256)

        features = backbone(x)

        assert len(features) == 4
        assert features[0].shape == (2, 64, 64, 64)  # 1/4
        assert features[1].shape == (2, 128, 32, 32)  # 1/8
        assert features[2].shape == (2, 256, 16, 16)  # 1/16
        assert features[3].shape == (2, 512, 8, 8)  # 1/32

    def test_resnet18_single_channel_input(self):
        """測試 ResNet18 接受單通道輸入"""
        backbone = ResNet18Backbone(pretrained=True)
        x = torch.randn(1, 1, 256, 256)

        features = backbone(x)

        assert features[0].shape[1] == 64

    def test_lightweight_output_shape(self):
        """測試輕量級 Backbone 輸出形狀"""
        backbone = LightweightBackbone(in_channels=1)
        x = torch.randn(2, 1, 256, 256)

        features = backbone(x)

        assert len(features) == 4
        assert features[0].shape == (2, 32, 128, 128)  # 1/2
        assert features[1].shape == (2, 64, 64, 64)  # 1/4
        assert features[2].shape == (2, 128, 32, 32)  # 1/8
        assert features[3].shape == (2, 256, 16, 16)  # 1/16


class TestHead:
    """預測頭測試類"""

    def test_heatmap_head_output_shape(self):
        """測試 Heatmap Head 輸出形狀"""
        head = HeatmapHead(in_channels=512, num_landmarks=5, output_stride=2)

        # 模擬 backbone 輸出
        features = [
            torch.randn(2, 64, 64, 64),
            torch.randn(2, 128, 32, 32),
            torch.randn(2, 256, 16, 16),
            torch.randn(2, 512, 8, 8),
        ]

        heatmaps = head(features)

        # output_stride=2 means H/2, so 256->128
        assert heatmaps.shape == (2, 5, 128, 128)

    def test_heatmap_head_value_range(self):
        """測試 Heatmap Head 輸出值範圍"""
        head = HeatmapHead(in_channels=512, num_landmarks=5)
        features = [torch.randn(2, 512, 8, 8)] * 4
        features[-1] = torch.randn(2, 512, 8, 8)

        heatmaps = head(features)

        assert heatmaps.min() >= 0.0
        assert heatmaps.max() <= 1.0

    def test_fpn_head_output_shape(self):
        """測試 FPN Head 輸出形狀"""
        head = FPNHead(
            in_channels_list=[64, 128, 256, 512],
            num_landmarks=5,
        )

        features = [
            torch.randn(2, 64, 64, 64),
            torch.randn(2, 128, 32, 32),
            torch.randn(2, 256, 16, 16),
            torch.randn(2, 512, 8, 8),
        ]

        heatmaps = head(features)

        assert heatmaps.shape == (2, 5, 64, 64)


class TestCenterDetectionNet:
    """完整模型測試類"""

    def test_model_forward(self):
        """測試模型前向傳播"""
        model = CenterDetectionNet(
            backbone="resnet18",
            num_landmarks=5,
            pretrained=False,
            output_stride=2,
        )

        x = torch.randn(2, 1, 256, 256)
        heatmaps = model(x)

        # output_stride=2 means H/2, so 256->128
        assert heatmaps.shape == (2, 5, 128, 128)

    def test_model_with_lightweight_backbone(self):
        """測試輕量級 Backbone"""
        model = CenterDetectionNet(
            backbone="lightweight",
            num_landmarks=5,
        )

        x = torch.randn(2, 1, 256, 256)
        heatmaps = model(x)

        # 輕量級 backbone 輸出尺寸不同
        assert heatmaps.shape[0] == 2
        assert heatmaps.shape[1] == 5

    def test_model_get_landmarks_argmax(self):
        """測試 argmax 解碼"""
        model = CenterDetectionNet(backbone="resnet18", pretrained=False)

        # 建立人工 heatmap
        heatmaps = torch.zeros(1, 5, 64, 64)
        # 設置峰值
        heatmaps[0, 0, 10, 20] = 1.0
        heatmaps[0, 1, 20, 30] = 1.0

        coords = model.get_landmarks(heatmaps, method="argmax")

        assert coords.shape == (1, 5, 2)
        assert coords[0, 0, 0] == 20  # x
        assert coords[0, 0, 1] == 10  # y
        assert coords[0, 1, 0] == 30  # x
        assert coords[0, 1, 1] == 20  # y

    def test_model_get_landmarks_weighted(self):
        """測試加權平均解碼"""
        model = CenterDetectionNet(backbone="resnet18", pretrained=False)

        # 建立 Gaussian-like heatmap
        heatmaps = torch.zeros(1, 5, 64, 64)
        # 在 (30, 40) 附近建立峰值
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                dist = (dx**2 + dy**2) ** 0.5
                heatmaps[0, 0, 40 + dy, 30 + dx] = max(0, 1 - dist / 3)

        coords = model.get_landmarks(heatmaps, method="weighted")

        assert coords.shape == (1, 5, 2)
        # 應該接近 (30, 40)
        assert abs(coords[0, 0, 0] - 30) < 1
        assert abs(coords[0, 0, 1] - 40) < 1

    def test_build_model(self):
        """測試 build_model 函數"""
        config = Config()
        config.pretrained = False

        model = build_model(config)

        assert isinstance(model, CenterDetectionNet)
        assert model.num_landmarks == config.num_landmarks


class TestModelOnDevice:
    """設備相關測試"""

    def test_model_on_cpu(self):
        """測試模型在 CPU 上運行"""
        model = CenterDetectionNet(backbone="resnet18", pretrained=False)
        model = model.to("cpu")

        x = torch.randn(1, 1, 256, 256, device="cpu")
        heatmaps = model(x)

        assert heatmaps.device.type == "cpu"

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(),
        reason="MPS not available"
    )
    def test_model_on_mps(self):
        """測試模型在 MPS 上運行"""
        device = torch.device("mps")
        model = CenterDetectionNet(backbone="resnet18", pretrained=False)
        model = model.to(device)

        x = torch.randn(1, 1, 256, 256, device=device)
        heatmaps = model(x)

        assert heatmaps.device.type == "mps"

    def test_model_parameter_count(self):
        """測試模型參數數量"""
        model = CenterDetectionNet(backbone="resnet18", pretrained=False)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # ResNet18 backbone + head 大約 11M 參數
        assert total_params > 1_000_000
        assert trainable_params == total_params  # 所有參數都可訓練


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
