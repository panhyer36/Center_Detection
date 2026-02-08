"""前處理模組測試"""
import pytest
import numpy as np
import tempfile
import os
import sys

# 添加專案根目錄到路徑
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.preprocessing import MRIPreprocessor


class TestMRIPreprocessor:
    """MRI 前處理器測試類"""

    @pytest.fixture
    def preprocessor(self):
        """建立前處理器實例"""
        return MRIPreprocessor(target_size=(256, 256))

    @pytest.fixture
    def sample_image(self):
        """建立測試用圖像"""
        return np.random.rand(320, 320).astype(np.float32)

    @pytest.fixture
    def sample_coords(self):
        """建立測試用座標"""
        return np.array([[160, 80], [160, 160], [160, 240]], dtype=np.float32)

    def test_resize_image_shape(self, preprocessor, sample_image):
        """測試 resize 後的圖像尺寸"""
        resized, scales = preprocessor.resize_image(sample_image)

        assert resized.shape == (256, 256)
        assert isinstance(scales, tuple)
        assert len(scales) == 2

    def test_resize_image_scales(self, preprocessor):
        """測試 resize 縮放比例正確性"""
        # 1024x1024 -> 256x256
        image = np.random.rand(1024, 1024).astype(np.float32)
        resized, scales = preprocessor.resize_image(image)

        assert abs(scales[0] - 0.25) < 1e-6  # scale_y
        assert abs(scales[1] - 0.25) < 1e-6  # scale_x

    def test_normalize_range(self, preprocessor, sample_image):
        """測試正規化後的數值範圍"""
        normalized = preprocessor.normalize(sample_image)

        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0
        assert normalized.dtype == np.float32

    def test_normalize_zero_image(self, preprocessor):
        """測試全零圖像的正規化"""
        zero_image = np.zeros((256, 256), dtype=np.float32)
        normalized = preprocessor.normalize(zero_image)

        assert np.all(normalized == 0)

    def test_normalize_constant_image(self, preprocessor):
        """測試常數圖像的正規化"""
        const_image = np.ones((256, 256), dtype=np.float32) * 100
        normalized = preprocessor.normalize(const_image)

        assert np.all(normalized == 0)

    def test_scale_coordinates(self, preprocessor, sample_coords):
        """測試座標縮放"""
        # 320x320 -> 256x256
        original_size = (320, 320)
        scaled = preprocessor.scale_coordinates(sample_coords, original_size)

        # 計算預期縮放
        scale = 256 / 320
        expected = sample_coords * scale

        np.testing.assert_allclose(scaled, expected, rtol=1e-5)

    def test_scale_coordinates_asymmetric(self, preprocessor):
        """測試非對稱縮放"""
        coords = np.array([[100, 200]], dtype=np.float32)
        original_size = (400, 200)  # H=400, W=200

        preprocessor_custom = MRIPreprocessor(target_size=(256, 256))
        scaled = preprocessor_custom.scale_coordinates(coords, original_size)

        # x: 100 * (256/200) = 128
        # y: 200 * (256/400) = 128
        expected = np.array([[128, 128]], dtype=np.float32)

        np.testing.assert_allclose(scaled, expected, rtol=1e-5)

    def test_scale_coordinates_preserves_count(self, preprocessor, sample_coords):
        """測試座標縮放保持點數不變"""
        original_size = (320, 320)
        scaled = preprocessor.scale_coordinates(sample_coords, original_size)

        assert scaled.shape == sample_coords.shape

    def test_load_labels_format(self, preprocessor, tmp_path):
        """測試載入 CSV 標注格式"""
        # 建立測試 CSV
        csv_content = "label,x,y,z\nL1,100,50,7\nL2,110,100,7\nL3,120,150,7\n"
        csv_path = tmp_path / "test_labels.csv"
        csv_path.write_text(csv_content)

        coords, labels = preprocessor.load_labels(str(csv_path))

        # load_labels 現在返回 3D 座標 (N, 3)
        assert coords.shape == (3, 3)
        assert len(labels) == 3
        assert labels == ["L1", "L2", "L3"]
        np.testing.assert_array_equal(coords[0], [100, 50, 7])

    def test_convert_axial_coords(self, preprocessor):
        """測試 Axial 視圖座標轉換"""
        # 測試座標: (x, y, z) = (100, 50, 7)
        # 對於 Axial 視圖，rot90 後:
        # canvas_x = x = 100
        # canvas_y = height - 1 - y
        coords_3d = np.array([[100, 50, 7], [200, 100, 7]], dtype=np.float32)
        slice_shape = (320, 320)  # rot90 後的 (H, W)

        canvas_coords = preprocessor.convert_axial_coords(coords_3d, slice_shape)

        # 驗證轉換
        assert canvas_coords.shape == (2, 2)
        # 第一個點: canvas_x = 100, canvas_y = 320 - 1 - 50 = 269
        np.testing.assert_array_almost_equal(canvas_coords[0], [100, 269])
        # 第二個點: canvas_x = 200, canvas_y = 320 - 1 - 100 = 219
        np.testing.assert_array_almost_equal(canvas_coords[1], [200, 219])

    def test_preprocess_without_labels(self, preprocessor, tmp_path):
        """測試無標注的前處理（需要真實 NIfTI 文件時跳過）"""
        # 這個測試需要真實的 NIfTI 文件
        pytest.skip("需要真實的 NIfTI 文件")


class TestPreprocessorIntegration:
    """整合測試（需要真實數據）"""

    @pytest.fixture
    def real_data_path(self):
        """真實數據路徑"""
        data_root = os.environ.get("SPINE_DATA_ROOT", "./data_root")
        return os.path.join(data_root, "Sagittal_T1")

    @pytest.fixture
    def preprocessor(self):
        return MRIPreprocessor(target_size=(256, 256))

    def test_load_real_nifti(self, preprocessor, real_data_path):
        """測試載入真實 NIfTI 文件"""
        import glob

        nifti_files = glob.glob(f"{real_data_path}/*.nii.gz")
        if not nifti_files:
            pytest.skip("找不到 NIfTI 文件")

        # load_nifti 現在返回 3 個值: (image_2d, original_3d_shape, mid_z)
        image_2d, original_shape, mid_z = preprocessor.load_nifti(nifti_files[0])

        # 驗證輸出
        assert len(image_2d.shape) == 2
        assert len(original_shape) == 3
        # Axial 視圖: data[:, :, mid_z] = (X, Y), rot90 後尺寸會交換
        # rot90 後: (Y, X) 形狀
        assert image_2d.shape[0] == original_shape[1]  # height = Y
        assert image_2d.shape[1] == original_shape[0]  # width = X
        assert 0 <= mid_z < original_shape[2]

    def test_full_preprocess_pipeline(self, preprocessor, real_data_path):
        """測試完整前處理流程"""
        import glob

        nifti_files = glob.glob(f"{real_data_path}/*.nii.gz")
        label_files = glob.glob(f"{real_data_path}/Labels/*.csv")

        if not nifti_files or not label_files:
            pytest.skip("找不到數據文件")

        # 找到匹配的 NIfTI 和標注文件
        nifti_path = nifti_files[0]
        nifti_stem = os.path.basename(nifti_path).replace(".nii.gz", "")

        label_path = None
        for lf in label_files:
            if nifti_stem in os.path.basename(lf):
                label_path = lf
                break

        if label_path is None:
            pytest.skip("找不到匹配的標注文件")

        result = preprocessor.preprocess(nifti_path, label_path)

        # 驗證輸出
        assert "image" in result
        assert result["image"].shape == (256, 256)
        assert result["image"].min() >= 0.0
        assert result["image"].max() <= 1.0

        assert "scaled_coords" in result
        assert result["scaled_coords"].shape[0] == 5  # L1-L5
        assert result["scaled_coords"].shape[1] == 2  # x, y

        assert "labels" in result
        assert len(result["labels"]) == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
