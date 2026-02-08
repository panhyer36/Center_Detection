"""指標測試"""
import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.metrics import LandmarkMetrics, MetricsAggregator


class TestLandmarkMetrics:
    """LandmarkMetrics 測試類"""

    @pytest.fixture
    def metrics(self):
        return LandmarkMetrics()

    def test_euclidean_distance(self, metrics):
        """測試歐氏距離計算"""
        pred = np.array([[0, 0], [3, 4]])
        target = np.array([[0, 0], [0, 0]])

        distances = metrics.euclidean_distance(pred, target)

        assert distances[0] == 0
        assert distances[1] == 5  # 3-4-5 三角形

    def test_mean_radial_error(self, metrics):
        """測試 MRE 計算"""
        pred = np.array([[0, 0], [3, 4], [0, 0], [6, 8], [0, 0]])
        target = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]])

        mre = metrics.mean_radial_error(pred, target)

        # (0 + 5 + 0 + 10 + 0) / 5 = 3
        assert mre == 3.0

    def test_mean_radial_error_with_spacing(self, metrics):
        """測試帶像素間距的 MRE"""
        pred = np.array([[0, 0], [3, 4]])
        target = np.array([[0, 0], [0, 0]])

        mre = metrics.mean_radial_error(pred, target, pixel_spacing=0.5)

        # (0 + 5) / 2 * 0.5 = 1.25
        assert mre == 1.25

    def test_successful_detection_rate(self, metrics):
        """測試 SDR 計算"""
        pred = np.array([[0, 0], [1, 0], [3, 0], [5, 0], [10, 0]])
        target = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]])

        # 距離: 0, 1, 3, 5, 10
        sdr = metrics.successful_detection_rate(
            pred, target, thresholds=[2, 4, 6]
        )

        # SDR@2: 0, 1 兩個 <= 2，40%
        # SDR@4: 0, 1, 3 三個 <= 4，60%
        # SDR@6: 0, 1, 3, 5 四個 <= 6，80%
        assert sdr["SDR@2mm"] == 40.0
        assert sdr["SDR@4mm"] == 60.0
        assert sdr["SDR@6mm"] == 80.0

    def test_per_landmark_error(self, metrics):
        """測試各標記點誤差"""
        pred = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]])
        target = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]])

        errors = metrics.per_landmark_error(pred, target)

        assert errors["L1"] == 0
        assert errors["L2"] == 1
        assert errors["L3"] == 2
        assert errors["L4"] == 3
        assert errors["L5"] == 4

    def test_compute_all_metrics(self, metrics):
        """測試計算所有指標"""
        pred = np.array([[0, 0], [3, 4], [0, 0], [6, 8], [0, 0]])
        target = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]])

        all_metrics = metrics.compute_all_metrics(pred, target)

        assert "MRE" in all_metrics
        assert "SDR@2.0mm" in all_metrics
        assert "per_landmark" in all_metrics


class TestMetricsAggregator:
    """MetricsAggregator 測試類"""

    def test_update_and_compute(self):
        """測試更新和計算"""
        agg = MetricsAggregator()

        # 第一批
        pred1 = np.array([[[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]]])
        target1 = np.array([[[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]]])
        agg.update(pred1, target1)

        # 第二批
        pred2 = np.array([[[1, 0], [2, 0], [3, 0], [4, 0], [5, 0]]])
        target2 = np.array([[[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]]])
        agg.update(pred2, target2)

        metrics = agg.compute()

        assert "MRE" in metrics
        assert "MRE_std" in metrics
        assert "per_landmark" in metrics
        assert len(agg.all_distances) == 10

    def test_reset(self):
        """測試重置"""
        agg = MetricsAggregator()

        pred = np.array([[[1, 0], [2, 0], [3, 0], [4, 0], [5, 0]]])
        target = np.array([[[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]]])
        agg.update(pred, target)

        assert len(agg.all_distances) == 5

        agg.reset()

        assert len(agg.all_distances) == 0

    def test_sdr_computation(self):
        """測試 SDR 計算"""
        agg = MetricsAggregator()

        # 所有距離都是 1
        pred = np.array([[[1, 0], [1, 0], [1, 0], [1, 0], [1, 0]]])
        target = np.array([[[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]]])
        agg.update(pred, target)

        metrics = agg.compute(thresholds=[0.5, 1.0, 2.0])

        assert metrics["SDR@0.5"] == 0.0  # 沒有 <= 0.5
        assert metrics["SDR@1.0"] == 100.0  # 全部 <= 1.0
        assert metrics["SDR@2.0"] == 100.0  # 全部 <= 2.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
