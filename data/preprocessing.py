"""MRI 前處理模組"""
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Tuple, Optional
import pandas as pd
from scipy.ndimage import zoom


class MRIPreprocessor:
    """MRI 前處理類"""

    def __init__(self, target_size: Tuple[int, int] = (256, 256)):
        """
        初始化前處理器

        Args:
            target_size: 目標圖像尺寸 (H, W)
        """
        self.target_size = target_size

    def load_nifti(self, path: str) -> Tuple[np.ndarray, Tuple[int, int, int], int]:
        """
        載入 NIfTI 文件並提取中間切片（Axial 視圖 - 高清）

        Args:
            path: NIfTI 文件路徑

        Returns:
            Tuple[np.ndarray, Tuple, int]: (2D 圖像, 原始 3D 維度, 中間切片索引)
        """
        img = nib.load(path)
        data = img.get_fdata()

        # 記錄原始維度 (X, Y, Z) = (high, high, low)
        original_shape = data.shape

        # 對於 Axial 視圖，提取 Z 軸中間切片（高清圖像）
        # data[x, y, z] -> 取 data[:, :, mid_z] 獲得 (X, Y) 切片
        mid_z = data.shape[2] // 2
        slice_2d = data[:, :, mid_z]  # shape: (X, Y)

        # 旋轉 90 度以匹配前端顯示（與可視化腳本一致）
        slice_2d = np.rot90(slice_2d)  # shape: (Y, X) -> 旋轉後

        return slice_2d, original_shape, mid_z

    def resize_image(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[float, float]]:
        """
        Resize 圖像到目標尺寸

        Args:
            image: 2D 圖像 (H, W)

        Returns:
            Tuple[np.ndarray, Tuple[float, float]]: (縮放後圖像, (scale_y, scale_x))
        """
        original_h, original_w = image.shape
        target_h, target_w = self.target_size

        # 計算縮放比例
        scale_y = target_h / original_h
        scale_x = target_w / original_w

        # 使用 scipy.ndimage.zoom 進行縮放
        resized = zoom(image, (scale_y, scale_x), order=1)  # 雙線性插值

        return resized, (scale_y, scale_x)

    def normalize(self, image: np.ndarray) -> np.ndarray:
        """
        正規化圖像到 [0, 1] 範圍

        Args:
            image: 輸入圖像

        Returns:
            np.ndarray: 正規化後的圖像
        """
        img_min = image.min()
        img_max = image.max()

        if img_max - img_min > 0:
            normalized = (image - img_min) / (img_max - img_min)
        else:
            normalized = np.zeros_like(image)

        return normalized.astype(np.float32)

    def scale_coordinates(
        self,
        coords: np.ndarray,
        original_size: Tuple[int, int],
        target_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        縮放座標到新尺寸

        Args:
            coords: (N, 2) 座標陣列，格式為 (x, y)
            original_size: 原始圖像尺寸 (H, W)
            target_size: 目標尺寸 (H, W)，預設使用 self.target_size

        Returns:
            np.ndarray: 縮放後的座標 (N, 2)
        """
        if target_size is None:
            target_size = self.target_size

        orig_h, orig_w = original_size
        target_h, target_w = target_size

        scale_x = target_w / orig_w
        scale_y = target_h / orig_h

        scaled_coords = coords.copy().astype(np.float32)
        scaled_coords[:, 0] = coords[:, 0] * scale_x  # x
        scaled_coords[:, 1] = coords[:, 1] * scale_y  # y

        return scaled_coords

    def load_labels(self, label_path: str) -> Tuple[np.ndarray, list]:
        """
        載入 CSV 標注文件，並按 L1-L5 順序排序

        Args:
            label_path: CSV 文件路徑

        Returns:
            Tuple[np.ndarray, list]: (原始座標陣列 (N, 3) [x,y,z], 標籤名稱列表)
        """
        df = pd.read_csv(label_path)

        # 定義標籤順序 (L1 -> L5)
        label_order = ["L1", "L2", "L3", "L4", "L5"]

        # 按標籤順序排序
        df["label_order"] = df["label"].apply(
            lambda x: label_order.index(x) if x in label_order else 999
        )
        df = df.sort_values("label_order").reset_index(drop=True)

        # 提取原始座標 (x, y, z)
        coords = df[["x", "y", "z"]].values.astype(np.float32)
        labels = df["label"].tolist()

        return coords, labels

    def convert_axial_coords(
        self,
        coords_3d: np.ndarray,
        slice_shape: Tuple[int, int],
    ) -> np.ndarray:
        """
        將 3D 座標轉換為 Axial 視圖的 2D canvas 座標

        對於 Axial 視圖：
        - 原始切片是 data[:, :, z] = (x, y)
        - rot90 旋轉後：canvas 形狀為 (Y, X)
        - 座標轉換：canvas_x = x, canvas_y = height - 1 - y

        Args:
            coords_3d: (N, 3) 原始座標 [x, y, z]
            slice_shape: rot90 後的切片形狀 (H, W)

        Returns:
            np.ndarray: (N, 2) canvas 座標 [canvas_x, canvas_y]
        """
        h = slice_shape[0]  # rot90 後的高度

        canvas_coords = np.zeros((coords_3d.shape[0], 2), dtype=np.float32)
        canvas_coords[:, 0] = coords_3d[:, 0]  # canvas_x = x
        canvas_coords[:, 1] = h - 1 - coords_3d[:, 1]  # canvas_y = height - 1 - y

        return canvas_coords

    def preprocess(
        self, nifti_path: str, label_path: Optional[str] = None
    ) -> dict:
        """
        完整的前處理流程

        Args:
            nifti_path: NIfTI 文件路徑
            label_path: 標注 CSV 文件路徑（可選）

        Returns:
            dict: 包含處理後的圖像和座標資訊
        """
        # 載入並提取中間切片（Axial 視圖，已 rot90）
        image_2d, original_3d_shape, mid_z = self.load_nifti(nifti_path)
        original_2d_size = image_2d.shape  # (H, W) - rot90 後的尺寸

        # Resize 圖像
        resized_image, scales = self.resize_image(image_2d)

        # 正規化
        normalized_image = self.normalize(resized_image)

        result = {
            "image": normalized_image,
            "original_3d_shape": original_3d_shape,
            "original_2d_size": original_2d_size,
            "scales": scales,
            "filename": Path(nifti_path).stem,
            "mid_slice_idx": mid_z,
        }

        # 如果有標注，一併處理
        if label_path is not None:
            coords_3d, labels = self.load_labels(label_path)

            # 轉換為 Axial 視圖的 2D canvas 座標
            canvas_coords = self.convert_axial_coords(coords_3d, original_2d_size)

            # 縮放到目標尺寸
            scaled_coords = self.scale_coordinates(canvas_coords, original_2d_size)

            result["original_coords_3d"] = coords_3d
            result["canvas_coords"] = canvas_coords
            result["scaled_coords"] = scaled_coords
            result["labels"] = labels

        return result
