"""主程式 - 包含可視化驗證"""
import argparse
import sys
import glob
import numpy as np
import torch
from pathlib import Path

from config.config import Config
from data.preprocessing import MRIPreprocessor
from data.dataset import SpineCenterDataset
from utils.heatmap import HeatmapGenerator
from utils.visualization import Visualizer
from utils.device import get_device, get_device_info


def visualize_preprocessing(config: Config):
    """可視化前處理結果"""
    print("\n=== 前處理可視化 ===")

    preprocessor = MRIPreprocessor(target_size=config.input_size)
    visualizer = Visualizer()

    # 獲取一個數據樣本
    data_path = config.get_modality_path("Sagittal_T1")
    labels_path = config.get_labels_path("Sagittal_T1")

    nifti_files = sorted(glob.glob(str(data_path / "*.nii.gz")))
    label_files = sorted(glob.glob(str(labels_path / "*.csv")))

    if not nifti_files or not label_files:
        print("找不到數據文件！")
        return

    # 找到匹配的文件對
    nifti_path = nifti_files[0]
    nifti_stem = Path(nifti_path).stem.replace(".nii", "")

    label_path = None
    for lf in label_files:
        if nifti_stem in Path(lf).stem:
            label_path = lf
            break

    if label_path is None:
        print("找不到匹配的標注文件！")
        return

    print(f"NIfTI 文件: {Path(nifti_path).name}")
    print(f"標注文件: {Path(label_path).name}")

    # 載入原始數據
    image_2d, original_shape = preprocessor.load_nifti(nifti_path)
    original_coords, labels = preprocessor.load_labels(label_path)

    print(f"原始 3D 維度: {original_shape}")
    print(f"提取的 2D 切片維度: {image_2d.shape}")

    # 前處理
    result = preprocessor.preprocess(nifti_path, label_path)

    print(f"Resize 後維度: {result['image'].shape}")
    print(f"原始座標範圍: x=[{original_coords[:,0].min():.0f}, {original_coords[:,0].max():.0f}], y=[{original_coords[:,1].min():.0f}, {original_coords[:,1].max():.0f}]")
    print(f"縮放後座標範圍: x=[{result['scaled_coords'][:,0].min():.0f}, {result['scaled_coords'][:,0].max():.0f}], y=[{result['scaled_coords'][:,1].min():.0f}, {result['scaled_coords'][:,1].max():.0f}]")

    # 繪製對比圖
    visualizer.plot_preprocessing_comparison(
        original_image=image_2d,
        resized_image=result["image"],
        original_coords=original_coords,
        resized_coords=result["scaled_coords"],
        title=f"Preprocessing: {result['filename']}",
        show=True,
    )


def visualize_heatmap_generation(config: Config):
    """可視化 Heatmap 生成"""
    print("\n=== Heatmap 生成可視化 ===")

    preprocessor = MRIPreprocessor(target_size=config.input_size)
    heatmap_gen = HeatmapGenerator(
        heatmap_size=config.heatmap_size, sigma=config.sigma
    )
    visualizer = Visualizer()

    # 獲取數據
    data_path = config.get_modality_path("Sagittal_T1")
    labels_path = config.get_labels_path("Sagittal_T1")

    nifti_files = sorted(glob.glob(str(data_path / "*.nii.gz")))
    label_files = sorted(glob.glob(str(labels_path / "*.csv")))

    if not nifti_files or not label_files:
        print("找不到數據文件！")
        return

    # 匹配文件
    nifti_path = nifti_files[0]
    nifti_stem = Path(nifti_path).stem.replace(".nii", "")

    label_path = None
    for lf in label_files:
        if nifti_stem in Path(lf).stem:
            label_path = lf
            break

    if label_path is None:
        return

    # 前處理
    result = preprocessor.preprocess(nifti_path, label_path)

    # 生成 Heatmaps
    heatmaps = heatmap_gen.generate_heatmaps(
        result["scaled_coords"], config.input_size
    )

    print(f"Heatmaps 維度: {heatmaps.shape}")
    print(f"Heatmap 值範圍: [{heatmaps.min():.4f}, {heatmaps.max():.4f}]")

    # 繪製
    visualizer.plot_heatmaps(
        result["image"],
        heatmaps,
        title="Generated Heatmaps",
        show=True,
    )

    # 測試解碼
    decoded_coords = heatmap_gen.decode_batch_heatmaps(
        heatmaps, config.input_size, method="weighted"
    )

    print("\n座標編碼-解碼驗證:")
    for i, name in enumerate(config.landmark_names):
        orig = result["scaled_coords"][i]
        decoded = decoded_coords[i]
        error = np.sqrt(np.sum((orig - decoded) ** 2))
        print(f"  {name}: 原始=({orig[0]:.1f}, {orig[1]:.1f}), 解碼=({decoded[0]:.1f}, {decoded[1]:.1f}), 誤差={error:.2f}")


def visualize_dataset(config: Config):
    """可視化 Dataset"""
    print("\n=== Dataset 可視化 ===")

    dataset = SpineCenterDataset(
        data_root=config.data_root,
        modality="Sagittal_T1",
        target_size=config.input_size,
        heatmap_size=config.heatmap_size,
        sigma=config.sigma,
        transform=None,
        split="train",
    )

    print(f"訓練集大小: {len(dataset)}")

    # 獲取一個樣本
    sample = dataset[0]

    print(f"圖像形狀: {sample['image'].shape}")
    print(f"Heatmaps 形狀: {sample['heatmaps'].shape}")
    print(f"標記點形狀: {sample['landmarks'].shape}")
    print(f"文件名: {sample['filename']}")

    visualizer = Visualizer()

    # 繪製圖像和標記點
    image = sample["image"].numpy()[0]  # 移除通道維度
    landmarks = sample["landmarks"].numpy()

    visualizer.plot_image_with_landmarks(
        image,
        landmarks,
        title=f"Dataset Sample: {sample['filename']}",
        show=True,
    )

    # 繪製 Heatmaps
    heatmaps = sample["heatmaps"].numpy()
    visualizer.plot_heatmaps(
        image,
        heatmaps,
        title="Dataset Heatmaps",
        show=True,
    )


def visualize_model_output(config: Config):
    """可視化模型輸出（需要訓練好的模型）"""
    print("\n=== 模型輸出可視化 ===")

    from models.center_net import build_model

    device = get_device(config.device)
    model = build_model(config).to(device)
    model.eval()

    # 建立測試輸入
    test_input = torch.randn(1, 1, config.input_size[0], config.input_size[1]).to(device)

    with torch.no_grad():
        output = model(test_input)

    print(f"輸入形狀: {test_input.shape}")
    print(f"輸出形狀: {output.shape}")
    print(f"輸出值範圍: [{output.min().item():.4f}, {output.max().item():.4f}]")

    # 檢查模型參數
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"總參數數: {total_params:,}")
    print(f"可訓練參數數: {trainable_params:,}")


def show_device_info():
    """顯示設備信息"""
    print("\n=== 設備信息 ===")
    info = get_device_info()

    print(f"MPS 可用: {info['mps_available']}")
    print(f"CUDA 可用: {info['cuda_available']}")

    if info['cuda_available']:
        print(f"  CUDA 設備數: {info['cuda_device_count']}")
        print(f"  CUDA 設備名: {info['cuda_device_name']}")

    device = get_device("auto")
    print(f"自動選擇設備: {device}")


def main():
    parser = argparse.ArgumentParser(description="Center Detection 主程式")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "preprocess", "heatmap", "dataset", "model", "device"],
        help="可視化模式",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="不顯示圖像（僅驗證）",
    )
    args = parser.parse_args()

    config = Config()

    print("=" * 50)
    print("Center Detection 可視化驗證")
    print("=" * 50)

    show_device_info()

    if args.mode in ["all", "preprocess"]:
        visualize_preprocessing(config)

    if args.mode in ["all", "heatmap"]:
        visualize_heatmap_generation(config)

    if args.mode in ["all", "dataset"]:
        visualize_dataset(config)

    if args.mode in ["all", "model"]:
        visualize_model_output(config)

    print("\n" + "=" * 50)
    print("可視化驗證完成！")
    print("=" * 50)


if __name__ == "__main__":
    main()
