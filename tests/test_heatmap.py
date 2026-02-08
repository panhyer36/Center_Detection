"""Heatmap 模組測試"""
import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.heatmap import HeatmapGenerator


class TestHeatmapGenerator:
    """Heatmap 生成器測試類"""

    @pytest.fixture
    def generator(self):
        """建立 Heatmap 生成器實例"""
        return HeatmapGenerator(heatmap_size=(64, 64), sigma=2.0)

    def test_single_heatmap_shape(self, generator):
        """測試單個 heatmap 尺寸"""
        center = (32.0, 32.0)
        heatmap = generator.generate_single_heatmap(center)

        assert heatmap.shape == (64, 64)
        assert heatmap.dtype == np.float32

    def test_heatmap_peak_at_center(self, generator):
        """測試 heatmap 峰值在中心點位置"""
        center = (30.0, 40.0)
        heatmap = generator.generate_single_heatmap(center)

        # 峰值應該在 (40, 30)（注意：y, x 順序）
        max_pos = np.unravel_index(heatmap.argmax(), heatmap.shape)

        # 允許 1 像素誤差
        assert abs(max_pos[0] - 40) <= 1  # y
        assert abs(max_pos[1] - 30) <= 1  # x

    def test_heatmap_value_range(self, generator):
        """測試 heatmap 數值範圍"""
        center = (32.0, 32.0)
        heatmap = generator.generate_single_heatmap(center)

        assert heatmap.min() >= 0.0
        assert heatmap.max() <= 1.0
        # 中心點的值應該接近 1
        assert heatmap.max() > 0.99

    def test_heatmap_gaussian_shape(self, generator):
        """測試 Gaussian 形狀（中心最高，向外遞減）"""
        center = (32.0, 32.0)
        heatmap = generator.generate_single_heatmap(center)

        center_val = heatmap[32, 32]
        neighbor_val = heatmap[32, 34]  # 2 pixels away
        far_val = heatmap[32, 42]  # 10 pixels away

        assert center_val > neighbor_val
        assert neighbor_val > far_val

    def test_generate_multiple_heatmaps(self, generator):
        """測試生成多個 heatmaps"""
        landmarks = np.array([[128, 64], [128, 128], [128, 192]], dtype=np.float32)
        image_size = (256, 256)

        heatmaps = generator.generate_heatmaps(landmarks, image_size)

        assert heatmaps.shape == (3, 64, 64)
        assert heatmaps.dtype == np.float32

    def test_heatmaps_coordinate_scaling(self, generator):
        """測試 heatmap 座標縮放正確性"""
        # 原圖中心 (128, 128) 應該對應 heatmap 中心 (32, 32)
        landmarks = np.array([[128, 128]], dtype=np.float32)
        image_size = (256, 256)

        heatmaps = generator.generate_heatmaps(landmarks, image_size)
        max_pos = np.unravel_index(heatmaps[0].argmax(), heatmaps[0].shape)

        assert abs(max_pos[0] - 32) <= 1  # y
        assert abs(max_pos[1] - 32) <= 1  # x


class TestHeatmapDecoding:
    """Heatmap 解碼測試類"""

    @pytest.fixture
    def generator(self):
        return HeatmapGenerator(heatmap_size=(64, 64), sigma=2.0)

    def test_decode_argmax(self, generator):
        """測試 argmax 解碼"""
        center = (30.0, 40.0)
        heatmap = generator.generate_single_heatmap(center)

        x, y = HeatmapGenerator.decode_heatmap_argmax(heatmap)

        assert abs(x - 30) <= 1
        assert abs(y - 40) <= 1

    def test_decode_weighted(self, generator):
        """測試加權平均解碼"""
        center = (30.5, 40.5)  # 亞像素位置
        heatmap = generator.generate_single_heatmap(center)

        x, y = HeatmapGenerator.decode_heatmap_weighted(heatmap)

        # 加權平均應該更接近真實位置
        assert abs(x - 30.5) < 1
        assert abs(y - 40.5) < 1

    def test_decode_weighted_subpixel_accuracy(self, generator):
        """測試加權平均的亞像素精度優於 argmax"""
        center = (30.3, 40.7)
        heatmap = generator.generate_single_heatmap(center)

        x_argmax, y_argmax = HeatmapGenerator.decode_heatmap_argmax(heatmap)
        x_weighted, y_weighted = HeatmapGenerator.decode_heatmap_weighted(heatmap)

        error_argmax = np.sqrt((x_argmax - 30.3) ** 2 + (y_argmax - 40.7) ** 2)
        error_weighted = np.sqrt((x_weighted - 30.3) ** 2 + (y_weighted - 40.7) ** 2)

        # 加權平均誤差應該更小（或至少不會更大）
        assert error_weighted <= error_argmax + 0.1

    def test_decode_zero_heatmap(self, generator):
        """測試解碼零 heatmap"""
        heatmap = np.zeros((64, 64), dtype=np.float32)

        x, y = HeatmapGenerator.decode_heatmap_argmax(heatmap)
        assert x == 0 and y == 0

        x, y = HeatmapGenerator.decode_heatmap_weighted(heatmap)
        assert x == 0 and y == 0

    def test_decode_batch_heatmaps(self, generator):
        """測試批量解碼 heatmaps"""
        landmarks = np.array([[128, 64], [128, 128], [128, 192]], dtype=np.float32)
        image_size = (256, 256)

        heatmaps = generator.generate_heatmaps(landmarks, image_size)
        decoded = generator.decode_batch_heatmaps(heatmaps, image_size, method="weighted")

        assert decoded.shape == (3, 2)

        # 驗證解碼後的座標接近原始座標
        for i in range(3):
            assert abs(decoded[i, 0] - landmarks[i, 0]) < 5
            assert abs(decoded[i, 1] - landmarks[i, 1]) < 5


class TestHeatmapRoundTrip:
    """Heatmap 生成-解碼往返測試"""

    @pytest.fixture
    def generator(self):
        return HeatmapGenerator(heatmap_size=(64, 64), sigma=2.0)

    def test_encode_decode_roundtrip(self, generator):
        """測試編碼-解碼往返精度"""
        original_landmarks = np.array(
            [[50, 30], [100, 80], [150, 130], [200, 180], [220, 230]],
            dtype=np.float32,
        )
        image_size = (256, 256)

        # 編碼
        heatmaps = generator.generate_heatmaps(original_landmarks, image_size)

        # 解碼
        decoded = generator.decode_batch_heatmaps(heatmaps, image_size, method="weighted")

        # 驗證誤差
        errors = np.sqrt(np.sum((decoded - original_landmarks) ** 2, axis=1))
        mean_error = errors.mean()

        # 平均誤差應該小於 5 像素（在 256x256 圖像上）
        assert mean_error < 5, f"Mean error {mean_error} is too large"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
