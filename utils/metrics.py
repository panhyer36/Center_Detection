"""評估指標模組"""
import numpy as np
from typing import Dict, List, Optional


class LandmarkMetrics:
    """標記點檢測評估指標"""

    def __init__(self, landmark_names: Optional[List[str]] = None):
        """
        初始化指標計算器

        Args:
            landmark_names: 標記點名稱列表
        """
        self.landmark_names = landmark_names or ["L1", "L2", "L3", "L4", "L5"]

    @staticmethod
    def euclidean_distance(
        pred: np.ndarray, target: np.ndarray
    ) -> np.ndarray:
        """
        計算歐氏距離

        Args:
            pred: (N, 2) 預測座標
            target: (N, 2) 真實座標

        Returns:
            np.ndarray: (N,) 距離
        """
        return np.sqrt(np.sum((pred - target) ** 2, axis=1))

    def mean_radial_error(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        pixel_spacing: float = 1.0,
    ) -> float:
        """
        計算平均徑向誤差 (MRE)

        Args:
            pred: (N, 2) 預測座標
            target: (N, 2) 真實座標
            pixel_spacing: 像素間距（mm/pixel）

        Returns:
            float: MRE（單位：mm 或 pixel）
        """
        distances = self.euclidean_distance(pred, target)
        return float(np.mean(distances) * pixel_spacing)

    def successful_detection_rate(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        thresholds: List[float] = [2.0, 2.5, 3.0, 4.0],
        pixel_spacing: float = 1.0,
    ) -> Dict[str, float]:
        """
        計算成功檢測率 (SDR)

        Args:
            pred: (N, 2) 預測座標
            target: (N, 2) 真實座標
            thresholds: 閾值列表（mm）
            pixel_spacing: 像素間距（mm/pixel）

        Returns:
            Dict[str, float]: 各閾值的成功率
        """
        distances = self.euclidean_distance(pred, target) * pixel_spacing

        sdr = {}
        for thresh in thresholds:
            success_rate = np.mean(distances <= thresh) * 100
            sdr[f"SDR@{thresh}mm"] = float(success_rate)

        return sdr

    def per_landmark_error(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        pixel_spacing: float = 1.0,
    ) -> Dict[str, float]:
        """
        計算每個標記點的單獨誤差

        Args:
            pred: (N, 2) 預測座標
            target: (N, 2) 真實座標
            pixel_spacing: 像素間距

        Returns:
            Dict[str, float]: 每個標記點的誤差
        """
        distances = self.euclidean_distance(pred, target) * pixel_spacing

        errors = {}
        for i, name in enumerate(self.landmark_names):
            if i < len(distances):
                errors[name] = float(distances[i])

        return errors

    def compute_all_metrics(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        pixel_spacing: float = 1.0,
    ) -> Dict:
        """
        計算所有指標

        Args:
            pred: (N, 2) 預測座標
            target: (N, 2) 真實座標
            pixel_spacing: 像素間距

        Returns:
            Dict: 所有指標
        """
        metrics = {
            "MRE": self.mean_radial_error(pred, target, pixel_spacing),
            **self.successful_detection_rate(pred, target, pixel_spacing=pixel_spacing),
            "per_landmark": self.per_landmark_error(pred, target, pixel_spacing),
        }
        return metrics


class MetricsAggregator:
    """指標聚合器（用於整個數據集）"""

    def __init__(self, landmark_names: Optional[List[str]] = None):
        self.landmark_names = landmark_names or ["L1", "L2", "L3", "L4", "L5"]
        self.reset()

    def reset(self):
        """重置聚合器"""
        self.all_distances = []
        self.per_landmark_distances = {name: [] for name in self.landmark_names}

    def update(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        pixel_spacing: float = 1.0,
    ):
        """
        更新聚合器

        Args:
            pred: (B, N, 2) 預測座標
            target: (B, N, 2) 真實座標
            pixel_spacing: 像素間距
        """
        if pred.ndim == 2:
            pred = pred[np.newaxis, ...]
            target = target[np.newaxis, ...]

        for b in range(pred.shape[0]):
            distances = np.sqrt(np.sum((pred[b] - target[b]) ** 2, axis=1))
            distances = distances * pixel_spacing

            self.all_distances.extend(distances.tolist())

            for i, name in enumerate(self.landmark_names):
                if i < len(distances):
                    self.per_landmark_distances[name].append(distances[i])

    def compute(self, thresholds: List[float] = [2.0, 4.0, 10.0]) -> Dict:
        """
        計算聚合指標

        Returns:
            Dict: 聚合指標
        """
        all_distances = np.array(self.all_distances)

        metrics = {
            "MRE": float(np.mean(all_distances)),
            "MRE_std": float(np.std(all_distances)),
            "MRE_median": float(np.median(all_distances)),
            "MRE_max": float(np.max(all_distances)),
        }

        # SDR
        for thresh in thresholds:
            metrics[f"SDR@{thresh}"] = float(np.mean(all_distances <= thresh) * 100)

        # Per landmark
        metrics["per_landmark"] = {}
        for name in self.landmark_names:
            if self.per_landmark_distances[name]:
                metrics["per_landmark"][name] = {
                    "mean": float(np.mean(self.per_landmark_distances[name])),
                    "std": float(np.std(self.per_landmark_distances[name])),
                }

        return metrics
