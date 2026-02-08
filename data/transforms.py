"""數據增強模組"""
import numpy as np
from typing import Tuple, Optional
import random


class Compose:
    """組合多個變換"""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(
        self, image: np.ndarray, landmarks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        for t in self.transforms:
            image, landmarks = t(image, landmarks)
        return image, landmarks


class RandomHorizontalFlip:
    """隨機水平翻轉"""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(
        self, image: np.ndarray, landmarks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if random.random() < self.p:
            h, w = image.shape
            image = np.fliplr(image).copy()

            # 翻轉 x 座標
            landmarks = landmarks.copy()
            landmarks[:, 0] = w - landmarks[:, 0] - 1

        return image, landmarks


class RandomRotation:
    """隨機旋轉"""

    def __init__(self, degrees: float = 15):
        self.degrees = degrees

    def __call__(
        self, image: np.ndarray, landmarks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        from scipy.ndimage import rotate as scipy_rotate

        angle = random.uniform(-self.degrees, self.degrees)

        h, w = image.shape
        center = (w / 2, h / 2)

        # 旋轉圖像
        rotated_image = scipy_rotate(image, angle, reshape=False, order=1, mode="constant")

        # 旋轉座標
        angle_rad = np.deg2rad(-angle)  # 負號因為座標旋轉方向相反
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

        rotated_landmarks = landmarks.copy()
        for i in range(len(landmarks)):
            x, y = landmarks[i]
            # 平移到原點
            x -= center[0]
            y -= center[1]
            # 旋轉
            new_x = x * cos_a - y * sin_a
            new_y = x * sin_a + y * cos_a
            # 平移回來
            rotated_landmarks[i, 0] = new_x + center[0]
            rotated_landmarks[i, 1] = new_y + center[1]

        return rotated_image.astype(np.float32), rotated_landmarks


class RandomScale:
    """隨機縮放"""

    def __init__(self, scale_range: Tuple[float, float] = (0.9, 1.1)):
        self.scale_range = scale_range

    def __call__(
        self, image: np.ndarray, landmarks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        from scipy.ndimage import zoom

        scale = random.uniform(*self.scale_range)

        h, w = image.shape

        # 縮放圖像
        scaled_image = zoom(image, scale, order=1)

        # 裁剪或填充到原始尺寸
        new_h, new_w = scaled_image.shape

        if scale > 1:
            # 裁剪
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            scaled_image = scaled_image[start_h : start_h + h, start_w : start_w + w]
            offset = (-start_w, -start_h)
        else:
            # 填充
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            padded = np.zeros((h, w), dtype=scaled_image.dtype)
            padded[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = scaled_image
            scaled_image = padded
            offset = (pad_w, pad_h)

        # 更新座標
        scaled_landmarks = landmarks.copy()
        scaled_landmarks[:, 0] = landmarks[:, 0] * scale + offset[0]
        scaled_landmarks[:, 1] = landmarks[:, 1] * scale + offset[1]

        return scaled_image.astype(np.float32), scaled_landmarks


class RandomBrightness:
    """隨機亮度調整"""

    def __init__(self, factor_range: Tuple[float, float] = (0.8, 1.2)):
        self.factor_range = factor_range

    def __call__(
        self, image: np.ndarray, landmarks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        factor = random.uniform(*self.factor_range)
        adjusted = image * factor
        adjusted = np.clip(adjusted, 0, 1)
        return adjusted.astype(np.float32), landmarks


class RandomContrast:
    """隨機對比度調整"""

    def __init__(self, factor_range: Tuple[float, float] = (0.8, 1.2)):
        self.factor_range = factor_range

    def __call__(
        self, image: np.ndarray, landmarks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        factor = random.uniform(*self.factor_range)
        mean = image.mean()
        adjusted = (image - mean) * factor + mean
        adjusted = np.clip(adjusted, 0, 1)
        return adjusted.astype(np.float32), landmarks


class GaussianNoise:
    """添加高斯噪聲"""

    def __init__(self, std: float = 0.02):
        self.std = std

    def __call__(
        self, image: np.ndarray, landmarks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        noise = np.random.normal(0, self.std, image.shape)
        noisy = image + noise
        noisy = np.clip(noisy, 0, 1)
        return noisy.astype(np.float32), landmarks


def get_train_transforms() -> Compose:
    """獲取訓練用的數據增強"""
    return Compose(
        [
            RandomHorizontalFlip(p=0.5),
            RandomRotation(degrees=10),
            RandomScale(scale_range=(0.95, 1.05)),
            RandomBrightness(factor_range=(0.9, 1.1)),
            RandomContrast(factor_range=(0.9, 1.1)),
            GaussianNoise(std=0.01),
        ]
    )


def get_val_transforms() -> Optional[Compose]:
    """獲取驗證/測試用的變換（無增強）"""
    return None
