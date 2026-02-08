"""配置參數模組"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple, List


@dataclass
class Config:
    """Center Detection 模型配置"""

    # 數據路徑 (透過環境變數 SPINE_DATA_ROOT 設定，或預設為 ./data_root)
    data_root: str = os.environ.get("SPINE_DATA_ROOT", "./data_root")
    model_save_dir: str = "./Model"

    # 支援的模態
    modalities: List[str] = field(default_factory=lambda: ["Sagittal_T1", "Sagittal_T1_FLAIR", "Sagittal_T2"])

    # 圖像設定
    input_size: Tuple[int, int] = (320, 320)  # Resize 目標尺寸
    heatmap_size: Tuple[int, int] = (160, 160)  # Heatmap 輸出尺寸（1/2 下採樣，更高精度）

    # Heatmap 參數
    sigma: float = 2.0  # Gaussian sigma（較小值提高定位精度）

    # 標記點
    num_landmarks: int = 5  # L1-L5
    landmark_names: List[str] = field(default_factory=lambda: ["L1", "L2", "L3", "L4", "L5"])

    # 訓練參數
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 500
    early_stopping_patience: int = 15

    # 數據分割
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    random_seed: int = 42

    # 模型設定
    backbone: str = "resnet34"  # 更深的網絡，更強的特徵提取
    pretrained: bool = True

    # 設備（自動檢測）
    device: str = "auto"

    def get_modality_path(self, modality: str) -> Path:
        """獲取特定模態的數據路徑"""
        return Path(self.data_root) / modality

    def get_labels_path(self, modality: str) -> Path:
        """獲取特定模態的標注路徑"""
        return Path(self.data_root) / modality / "Labels"

    def get_model_save_path(self) -> Path:
        """獲取模型儲存路徑"""
        path = Path(self.model_save_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
