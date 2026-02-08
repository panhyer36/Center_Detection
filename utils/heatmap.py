"""Heatmap 生成與解碼模組"""
import numpy as np
from typing import Tuple, Optional


class HeatmapGenerator:
    """Heatmap 生成器"""

    def __init__(
        self,
        heatmap_size: Tuple[int, int] = (64, 64),
        sigma: float = 2.0,
    ):
        """
        初始化 Heatmap 生成器

        Args:
            heatmap_size: Heatmap 尺寸 (H, W)
            sigma: Gaussian 標準差（在 heatmap 座標系下）
        """
        self.heatmap_size = heatmap_size
        self.sigma = sigma

    def generate_single_heatmap(
        self, center: Tuple[float, float], size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        生成單個標記點的 Gaussian heatmap

        Args:
            center: (x, y) 在 heatmap 座標系中的中心點
            size: heatmap 尺寸 (H, W)，預設使用 self.heatmap_size

        Returns:
            np.ndarray: (H, W) heatmap
        """
        if size is None:
            size = self.heatmap_size

        h, w = size
        cx, cy = center

        # 建立座標網格
        x = np.arange(0, w, 1, dtype=np.float32)
        y = np.arange(0, h, 1, dtype=np.float32)
        yy, xx = np.meshgrid(y, x, indexing="ij")

        # 計算 Gaussian
        heatmap = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * self.sigma**2))

        return heatmap.astype(np.float32)

    def generate_heatmaps(
        self,
        landmarks: np.ndarray,
        image_size: Tuple[int, int],
    ) -> np.ndarray:
        """
        為多個標記點生成 heatmaps

        Args:
            landmarks: (N, 2) 在原圖座標系的標記點，格式為 (x, y)
            image_size: 原圖尺寸 (H, W)

        Returns:
            np.ndarray: (N, h, w) heatmap 陣列
        """
        n_landmarks = landmarks.shape[0]
        h, w = self.heatmap_size
        img_h, img_w = image_size

        # 計算座標縮放比例
        scale_x = w / img_w
        scale_y = h / img_h

        heatmaps = np.zeros((n_landmarks, h, w), dtype=np.float32)

        for i, (x, y) in enumerate(landmarks):
            # 轉換到 heatmap 座標系
            hm_x = x * scale_x
            hm_y = y * scale_y

            # 生成 heatmap
            heatmaps[i] = self.generate_single_heatmap((hm_x, hm_y))

        return heatmaps

    @staticmethod
    def decode_heatmap_argmax(heatmap: np.ndarray) -> Tuple[float, float]:
        """
        使用 argmax 解碼 heatmap 得到座標

        Args:
            heatmap: (H, W) heatmap

        Returns:
            Tuple[float, float]: (x, y) 座標
        """
        flat_idx = heatmap.argmax()
        y, x = np.unravel_index(flat_idx, heatmap.shape)
        return float(x), float(y)

    @staticmethod
    def decode_heatmap_weighted(
        heatmap: np.ndarray, threshold: float = 0.5
    ) -> Tuple[float, float]:
        """
        使用加權平均解碼 heatmap 得到座標（亞像素精度）

        Args:
            heatmap: (H, W) heatmap
            threshold: 閾值（相對於最大值的比例）

        Returns:
            Tuple[float, float]: (x, y) 座標
        """
        # 建立遮罩
        max_val = heatmap.max()
        if max_val == 0:
            return HeatmapGenerator.decode_heatmap_argmax(heatmap)

        mask = heatmap > threshold * max_val

        if mask.sum() == 0:
            return HeatmapGenerator.decode_heatmap_argmax(heatmap)

        # 獲取座標
        y_coords, x_coords = np.where(mask)
        weights = heatmap[mask]

        # 加權平均
        x = np.average(x_coords, weights=weights)
        y = np.average(y_coords, weights=weights)

        return float(x), float(y)

    def decode_batch_heatmaps(
        self,
        heatmaps: np.ndarray,
        image_size: Tuple[int, int],
        method: str = "weighted",
    ) -> np.ndarray:
        """
        解碼一批 heatmaps 並轉換回原圖座標

        Args:
            heatmaps: (N, H, W) heatmap 陣列
            image_size: 原圖尺寸 (H, W)
            method: 解碼方法 ("argmax" 或 "weighted")

        Returns:
            np.ndarray: (N, 2) 座標陣列，格式為 (x, y)
        """
        n_landmarks = heatmaps.shape[0]
        h, w = heatmaps.shape[1], heatmaps.shape[2]
        img_h, img_w = image_size

        # 計算座標縮放比例
        scale_x = img_w / w
        scale_y = img_h / h

        coords = np.zeros((n_landmarks, 2), dtype=np.float32)

        decode_fn = (
            self.decode_heatmap_weighted
            if method == "weighted"
            else self.decode_heatmap_argmax
        )

        for i in range(n_landmarks):
            hm_x, hm_y = decode_fn(heatmaps[i])

            # 轉換回原圖座標
            coords[i, 0] = hm_x * scale_x
            coords[i, 1] = hm_y * scale_y

        return coords
