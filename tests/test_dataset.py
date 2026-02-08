"""Dataset 模組測試"""
import pytest
import numpy as np
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import SpineCenterDataset
from data.transforms import (
    Compose,
    RandomHorizontalFlip,
    RandomRotation,
    RandomScale,
    RandomBrightness,
    get_train_transforms,
)


class TestTransforms:
    """數據增強測試類"""

    @pytest.fixture
    def sample_data(self):
        """建立測試數據"""
        image = np.random.rand(256, 256).astype(np.float32)
        landmarks = np.array(
            [[128, 50], [128, 100], [128, 150], [128, 200], [128, 230]],
            dtype=np.float32,
        )
        return image, landmarks

    def test_horizontal_flip(self, sample_data):
        """測試水平翻轉"""
        image, landmarks = sample_data
        flip = RandomHorizontalFlip(p=1.0)  # 強制翻轉

        flipped_image, flipped_landmarks = flip(image.copy(), landmarks.copy())

        # 驗證圖像翻轉
        np.testing.assert_array_almost_equal(flipped_image, np.fliplr(image))

        # 驗證 x 座標翻轉
        expected_x = 256 - landmarks[:, 0] - 1
        np.testing.assert_array_almost_equal(flipped_landmarks[:, 0], expected_x)

    def test_rotation_preserves_shape(self, sample_data):
        """測試旋轉保持形狀"""
        image, landmarks = sample_data
        rotate = RandomRotation(degrees=15)

        rotated_image, rotated_landmarks = rotate(image.copy(), landmarks.copy())

        assert rotated_image.shape == image.shape
        assert rotated_landmarks.shape == landmarks.shape

    def test_scale_preserves_shape(self, sample_data):
        """測試縮放保持形狀"""
        image, landmarks = sample_data
        scale = RandomScale(scale_range=(0.8, 1.2))

        scaled_image, scaled_landmarks = scale(image.copy(), landmarks.copy())

        assert scaled_image.shape == image.shape
        assert scaled_landmarks.shape == landmarks.shape

    def test_brightness(self, sample_data):
        """測試亮度調整"""
        image, landmarks = sample_data
        brightness = RandomBrightness(factor_range=(0.5, 0.5))  # 固定 0.5

        adjusted_image, _ = brightness(image.copy(), landmarks.copy())

        # 亮度降低到 0.5 倍
        expected = np.clip(image * 0.5, 0, 1)
        np.testing.assert_array_almost_equal(adjusted_image, expected)

    def test_compose(self, sample_data):
        """測試組合變換"""
        image, landmarks = sample_data
        transforms = Compose([RandomBrightness(factor_range=(1.0, 1.0))])

        result_image, result_landmarks = transforms(image.copy(), landmarks.copy())

        # 無變化的亮度調整
        np.testing.assert_array_almost_equal(result_image, image)
        np.testing.assert_array_almost_equal(result_landmarks, landmarks)

    def test_train_transforms(self, sample_data):
        """測試訓練變換"""
        image, landmarks = sample_data
        transforms = get_train_transforms()

        result_image, result_landmarks = transforms(image.copy(), landmarks.copy())

        assert result_image.shape == image.shape
        assert result_landmarks.shape == landmarks.shape
        assert result_image.dtype == np.float32


class TestSpineCenterDataset:
    """數據集測試類"""

    @pytest.fixture
    def real_data_root(self):
        """真實數據根目錄"""
        return os.environ.get("SPINE_DATA_ROOT", "./data_root")

    def test_dataset_initialization(self, real_data_root):
        """測試數據集初始化"""
        dataset = SpineCenterDataset(
            data_root=real_data_root,
            modalities=["Sagittal_T1"],
            split="train",
        )

        assert len(dataset) > 0

    def test_dataset_item_shape(self, real_data_root):
        """測試數據項形狀"""
        dataset = SpineCenterDataset(
            data_root=real_data_root,
            modalities=["Sagittal_T1"],
            target_size=(256, 256),
            heatmap_size=(64, 64),
            split="train",
        )

        item = dataset[0]

        assert item["image"].shape == (1, 256, 256)
        assert item["heatmaps"].shape == (5, 64, 64)
        assert item["landmarks"].shape == (5, 2)

    def test_dataset_item_types(self, real_data_root):
        """測試數據項類型"""
        dataset = SpineCenterDataset(
            data_root=real_data_root,
            modalities=["Sagittal_T1"],
            split="train",
        )

        item = dataset[0]

        assert isinstance(item["image"], torch.Tensor)
        assert isinstance(item["heatmaps"], torch.Tensor)
        assert isinstance(item["landmarks"], torch.Tensor)
        assert isinstance(item["filename"], str)

    def test_dataset_split_sizes(self, real_data_root):
        """測試數據分割大小"""
        train_dataset = SpineCenterDataset(
            data_root=real_data_root,
            modalities=["Sagittal_T1"],
            split="train",
            train_ratio=0.8,
            val_ratio=0.1,
        )

        val_dataset = SpineCenterDataset(
            data_root=real_data_root,
            modalities=["Sagittal_T1"],
            split="val",
            train_ratio=0.8,
            val_ratio=0.1,
        )

        test_dataset = SpineCenterDataset(
            data_root=real_data_root,
            modalities=["Sagittal_T1"],
            split="test",
            train_ratio=0.8,
            val_ratio=0.1,
        )

        total = len(train_dataset) + len(val_dataset) + len(test_dataset)

        # 確保分割合理
        assert len(train_dataset) > len(val_dataset)
        assert len(train_dataset) > len(test_dataset)
        assert total > 0

    def test_heatmap_peak_location(self, real_data_root):
        """測試 heatmap 峰值位置"""
        dataset = SpineCenterDataset(
            data_root=real_data_root,
            modalities=["Sagittal_T1"],
            target_size=(256, 256),
            heatmap_size=(64, 64),
            split="train",
            transform=None,  # 無增強
        )

        item = dataset[0]
        heatmaps = item["heatmaps"].numpy()
        landmarks = item["landmarks"].numpy()

        # 驗證每個 heatmap 的峰值位置
        for i in range(5):
            heatmap = heatmaps[i]
            max_pos = np.unravel_index(heatmap.argmax(), heatmap.shape)

            # 座標從 256 縮放到 64
            expected_x = landmarks[i, 0] * (64 / 256)
            expected_y = landmarks[i, 1] * (64 / 256)

            # 允許 2 像素誤差
            assert abs(max_pos[1] - expected_x) <= 2  # x
            assert abs(max_pos[0] - expected_y) <= 2  # y

    def test_image_normalization(self, real_data_root):
        """測試圖像正規化"""
        dataset = SpineCenterDataset(
            data_root=real_data_root,
            modalities=["Sagittal_T1"],
            split="train",
            transform=None,
        )

        item = dataset[0]
        image = item["image"]

        assert image.min() >= 0.0
        assert image.max() <= 1.0


class TestDataLoader:
    """DataLoader 測試類"""

    @pytest.fixture
    def real_data_root(self):
        return os.environ.get("SPINE_DATA_ROOT", "./data_root")

    def test_dataloader_batch(self, real_data_root):
        """測試 DataLoader 批次"""
        from data.dataset import create_data_loaders
        from config.config import Config

        config = Config()
        config.data_root = real_data_root

        train_loader, val_loader, test_loader = create_data_loaders(
            config, batch_size=4, num_workers=0
        )

        batch = next(iter(train_loader))

        assert batch["image"].shape[0] <= 4  # 批次大小
        assert batch["image"].shape[1] == 1  # 通道數
        assert batch["heatmaps"].shape[1] == 5  # 標記點數


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
