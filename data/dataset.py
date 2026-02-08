"""PyTorch Dataset 模組"""
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, Tuple, List, Dict
from pathlib import Path

from .preprocessing import MRIPreprocessor
from .transforms import Compose


class SpineCenterDataset(Dataset):
    """脊椎中心點檢測數據集"""

    def __init__(
        self,
        data_root: str,
        modalities: Optional[List[str]] = None,
        target_size: Tuple[int, int] = (256, 256),
        heatmap_size: Tuple[int, int] = (64, 64),
        sigma: float = 2.0,
        transform: Optional[Compose] = None,
        split: str = "train",
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        random_seed: int = 42,
    ):
        """
        初始化數據集

        Args:
            data_root: 數據根目錄
            modalities: MRI 模態列表（如 ["Sagittal_T1", "Sagittal_T1_FLAIR", "Sagittal_T2"]）
                       如果為 None，則使用 ["Sagittal_T1"]
            target_size: 目標圖像尺寸
            heatmap_size: Heatmap 尺寸
            sigma: Gaussian sigma
            transform: 數據增強變換
            split: 數據分割（train, val, test）
            train_ratio: 訓練集比例
            val_ratio: 驗證集比例
            random_seed: 隨機種子
        """
        self.data_root = Path(data_root)
        self.modalities = modalities if modalities is not None else ["Sagittal_T1"]
        self.target_size = target_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.transform = transform
        self.split = split

        # 初始化前處理器
        self.preprocessor = MRIPreprocessor(target_size=target_size)

        # 載入數據對（從所有模態）
        self.data_pairs = self._load_data_pairs()

        # 分割數據
        self._split_data(train_ratio, val_ratio, random_seed)

    def _load_data_pairs(self) -> List[Dict]:
        """載入 NIfTI 和標注文件對（從所有模態）"""
        data_pairs = []

        for modality in self.modalities:
            modality_path = self.data_root / modality
            labels_path = modality_path / "Labels"

            # 檢查模態目錄是否存在
            if not modality_path.exists():
                print(f"警告: 模態目錄不存在，跳過: {modality_path}")
                continue

            # 獲取所有 NIfTI 文件
            nifti_files = sorted(glob.glob(str(modality_path / "*.nii.gz")))

            # 獲取所有標注文件
            label_files = sorted(glob.glob(str(labels_path / "*.csv")))

            # 建立標注文件名映射
            label_map = {}
            for lf in label_files:
                stem = Path(lf).stem
                label_map[stem] = lf

            # 匹配數據對
            for nf in nifti_files:
                stem = Path(nf).stem.replace(".nii", "")
                if stem in label_map:
                    data_pairs.append(
                        {
                            "nifti_path": nf,
                            "label_path": label_map[stem],
                            "filename": stem,
                            "modality": modality,
                        }
                    )

        return data_pairs

    def _split_data(
        self, train_ratio: float, val_ratio: float, random_seed: int
    ) -> None:
        """分割數據集"""
        np.random.seed(random_seed)
        indices = np.random.permutation(len(self.data_pairs))

        n_train = int(len(indices) * train_ratio)
        n_val = int(len(indices) * val_ratio)

        if self.split == "train":
            selected_indices = indices[:n_train]
        elif self.split == "val":
            selected_indices = indices[n_train : n_train + n_val]
        else:  # test
            selected_indices = indices[n_train + n_val :]

        self.data_pairs = [self.data_pairs[i] for i in selected_indices]

    def __len__(self) -> int:
        return len(self.data_pairs)

    def __getitem__(self, idx: int) -> Dict:
        """
        獲取一個數據樣本

        Returns:
            dict: {
                'image': Tensor (1, H, W),
                'heatmaps': Tensor (5, h, w),
                'landmarks': Tensor (5, 2),
                'original_size': Tuple,
                'filename': str
            }
        """
        data_pair = self.data_pairs[idx]

        # 前處理
        result = self.preprocessor.preprocess(
            data_pair["nifti_path"], data_pair["label_path"]
        )

        image = result["image"]
        landmarks = result["scaled_coords"]

        # 數據增強
        if self.transform is not None:
            image, landmarks = self.transform(image, landmarks)

        # 生成 Heatmap
        heatmaps = self._generate_heatmaps(landmarks)

        # 轉換為 Tensor
        image_tensor = torch.from_numpy(image).unsqueeze(0)  # (1, H, W)
        heatmaps_tensor = torch.from_numpy(heatmaps)  # (5, h, w)
        landmarks_tensor = torch.from_numpy(landmarks)  # (5, 2)

        return {
            "image": image_tensor,
            "heatmaps": heatmaps_tensor,
            "landmarks": landmarks_tensor,
            "original_size": result["original_2d_size"],
            "filename": data_pair["filename"],
        }

    def _generate_heatmaps(self, landmarks: np.ndarray) -> np.ndarray:
        """
        生成 Heatmaps

        Args:
            landmarks: (N, 2) 座標，在 target_size 座標系下

        Returns:
            np.ndarray: (N, h, w) heatmaps
        """
        n_landmarks = landmarks.shape[0]
        h, w = self.heatmap_size
        img_h, img_w = self.target_size

        # 計算座標縮放
        scale_x = w / img_w
        scale_y = h / img_h

        heatmaps = np.zeros((n_landmarks, h, w), dtype=np.float32)

        # 建立座標網格
        x = np.arange(0, w, 1, dtype=np.float32)
        y = np.arange(0, h, 1, dtype=np.float32)
        yy, xx = np.meshgrid(y, x, indexing="ij")

        for i, (lm_x, lm_y) in enumerate(landmarks):
            # 轉換到 heatmap 座標系
            hm_x = lm_x * scale_x
            hm_y = lm_y * scale_y

            # 生成 Gaussian heatmap
            heatmaps[i] = np.exp(
                -((xx - hm_x) ** 2 + (yy - hm_y) ** 2) / (2 * self.sigma**2)
            )

        return heatmaps


def create_data_loaders(
    config,
    batch_size: Optional[int] = None,
    num_workers: int = 0,
) -> Tuple[torch.utils.data.DataLoader, ...]:
    """
    創建訓練、驗證、測試 DataLoader

    Args:
        config: 配置對象
        batch_size: 批次大小（None 則使用 config 中的值）
        num_workers: 數據加載工作進程數

    Returns:
        Tuple: (train_loader, val_loader, test_loader)
    """
    from .transforms import get_train_transforms, get_val_transforms

    if batch_size is None:
        batch_size = config.batch_size

    train_dataset = SpineCenterDataset(
        data_root=config.data_root,
        modalities=config.modalities,
        target_size=config.input_size,
        heatmap_size=config.heatmap_size,
        sigma=config.sigma,
        transform=get_train_transforms(),
        split="train",
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        random_seed=config.random_seed,
    )

    val_dataset = SpineCenterDataset(
        data_root=config.data_root,
        modalities=config.modalities,
        target_size=config.input_size,
        heatmap_size=config.heatmap_size,
        sigma=config.sigma,
        transform=get_val_transforms(),
        split="val",
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        random_seed=config.random_seed,
    )

    test_dataset = SpineCenterDataset(
        data_root=config.data_root,
        modalities=config.modalities,
        target_size=config.input_size,
        heatmap_size=config.heatmap_size,
        sigma=config.sigma,
        transform=get_val_transforms(),
        split="test",
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        random_seed=config.random_seed,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,  # MPS 不支援 pin_memory
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, val_loader, test_loader
