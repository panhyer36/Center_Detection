"""推論腳本"""
import argparse
import torch
import numpy as np
from pathlib import Path

from config.config import Config
from data.preprocessing import MRIPreprocessor
from models.center_net import CenterDetectionNet
from utils.device import get_device
from utils.visualization import Visualizer


def load_model(checkpoint_path: str, device: torch.device) -> CenterDetectionNet:
    """載入模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get("config", {})

    model = CenterDetectionNet(
        backbone=model_config.get("backbone", "resnet18"),
        num_landmarks=model_config.get("num_landmarks", 5),
        pretrained=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model


def predict_single_image(
    model: CenterDetectionNet,
    image_path: str,
    config: Config,
    device: torch.device,
) -> dict:
    """
    對單張圖像進行預測

    Args:
        model: 模型
        image_path: NIfTI 圖像路徑
        config: 配置
        device: 設備

    Returns:
        dict: 預測結果
    """
    preprocessor = MRIPreprocessor(target_size=config.input_size)

    # 前處理
    result = preprocessor.preprocess(image_path)
    image = result["image"]
    original_2d_size = result["original_2d_size"]

    # 轉換為張量
    image_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)

    # 推論
    with torch.no_grad():
        pred_heatmaps = model(image_tensor)
        pred_coords = model.get_landmarks(pred_heatmaps, method="weighted")

    # 轉換回原圖座標
    scale_heatmap_to_input = config.input_size[0] / config.heatmap_size[0]
    pred_coords_input = pred_coords.cpu().numpy()[0] * scale_heatmap_to_input

    # 轉換回原圖座標
    scale_input_to_original_y = original_2d_size[0] / config.input_size[0]
    scale_input_to_original_x = original_2d_size[1] / config.input_size[1]

    pred_coords_original = pred_coords_input.copy()
    pred_coords_original[:, 0] *= scale_input_to_original_x
    pred_coords_original[:, 1] *= scale_input_to_original_y

    return {
        "image": image,
        "pred_coords_input": pred_coords_input,
        "pred_coords_original": pred_coords_original,
        "heatmaps": pred_heatmaps.cpu().numpy()[0],
        "original_2d_size": original_2d_size,
        "filename": result["filename"],
    }


def main():
    parser = argparse.ArgumentParser(description="Center Detection 推論")
    parser.add_argument(
        "image_path",
        type=str,
        help="NIfTI 圖像路徑",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="Model/best_model.pth",
        help="模型檢查點路徑",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="輸出圖像路徑",
    )
    parser.add_argument(
        "--show-heatmaps",
        action="store_true",
        help="顯示 heatmaps",
    )
    args = parser.parse_args()

    config = Config()
    device = get_device(config.device)
    print(f"使用設備: {device}")

    # 載入模型
    print(f"載入模型: {args.checkpoint}")
    model = load_model(args.checkpoint, device)

    # 預測
    print(f"處理圖像: {args.image_path}")
    result = predict_single_image(model, args.image_path, config, device)

    # 輸出結果
    print("\n=== 預測結果 ===")
    print(f"檔案: {result['filename']}")
    print(f"原圖尺寸: {result['original_2d_size']}")
    print("\n標記點座標（原圖座標系）:")

    landmark_names = config.landmark_names
    for i, (x, y) in enumerate(result["pred_coords_original"]):
        name = landmark_names[i] if i < len(landmark_names) else f"P{i}"
        print(f"  {name}: ({x:.1f}, {y:.1f})")

    # 可視化
    visualizer = Visualizer()

    if args.output:
        save_path = args.output
    else:
        save_path = None

    visualizer.plot_image_with_landmarks(
        result["image"],
        result["pred_coords_input"],
        title=f"Prediction: {result['filename']}",
        save_path=save_path,
        show=True,
    )

    if args.show_heatmaps:
        visualizer.plot_heatmaps(
            result["image"],
            result["heatmaps"],
            title="Prediction Heatmaps",
            show=True,
        )


if __name__ == "__main__":
    main()
