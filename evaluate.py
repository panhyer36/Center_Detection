"""評估腳本"""
import argparse
import torch
from pathlib import Path
from tqdm import tqdm
import numpy as np
import json

from config.config import Config
from data.dataset import SpineCenterDataset
from models.center_net import CenterDetectionNet
from utils.device import get_device
from utils.metrics import MetricsAggregator


def load_model(checkpoint_path: str, device: torch.device) -> CenterDetectionNet:
    """
    載入模型

    Args:
        checkpoint_path: 檢查點路徑
        device: 設備

    Returns:
        CenterDetectionNet: 載入的模型
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # 從檢查點獲取配置
    model_config = checkpoint.get("config", {})

    model = CenterDetectionNet(
        backbone=model_config.get("backbone", "resnet18"),
        num_landmarks=model_config.get("num_landmarks", 5),
        pretrained=False,  # 載入時不需要預訓練權重
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"載入模型 from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"驗證 loss: {checkpoint.get('val_loss', 'unknown')}")

    return model


def evaluate_model(
    model: CenterDetectionNet,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
    config: Config,
) -> dict:
    """
    評估模型

    Args:
        model: 模型
        data_loader: 數據加載器
        device: 設備
        config: 配置

    Returns:
        dict: 評估指標
    """
    metrics_agg = MetricsAggregator()
    all_predictions = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            images = batch["image"].to(device)
            landmarks = batch["landmarks"]
            filenames = batch["filename"]

            pred_heatmaps = model(images)
            pred_coords = model.get_landmarks(pred_heatmaps, method="weighted")

            # 縮放回輸入尺寸
            scale = config.input_size[0] / config.heatmap_size[0]
            pred_coords_scaled = pred_coords.cpu().numpy() * scale

            metrics_agg.update(pred_coords_scaled, landmarks.numpy())

            # 保存預測結果
            for i, filename in enumerate(filenames):
                all_predictions.append({
                    "filename": filename,
                    "predicted": pred_coords_scaled[i].tolist(),
                    "ground_truth": landmarks[i].numpy().tolist(),
                })

    metrics = metrics_agg.compute()
    metrics["predictions"] = all_predictions

    return metrics


def main():
    parser = argparse.ArgumentParser(description="評估 Center Detection 模型")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="Model/best_model.pth",
        help="模型檢查點路徑",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="評估的數據分割",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="輸出結果 JSON 文件路徑",
    )
    args = parser.parse_args()

    config = Config()
    device = get_device(config.device)
    print(f"使用設備: {device}")

    # 載入模型
    model = load_model(args.checkpoint, device)

    # 建立數據集
    dataset = SpineCenterDataset(
        data_root=config.data_root,
        modality="Sagittal_T1",
        target_size=config.input_size,
        heatmap_size=config.heatmap_size,
        sigma=config.sigma,
        transform=None,
        split=args.split,
    )

    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=config.batch_size, shuffle=False, num_workers=0
    )

    print(f"評估 {args.split} 集，共 {len(dataset)} 樣本")

    # 評估
    metrics = evaluate_model(model, data_loader, device, config)

    # 輸出結果
    print("\n=== 評估結果 ===")
    print(f"MRE: {metrics['MRE']:.2f} +/- {metrics['MRE_std']:.2f} pixels")
    print(f"Median: {metrics['MRE_median']:.2f}, Max: {metrics['MRE_max']:.2f}")
    print(f"SDR@2.0: {metrics.get('SDR@2.0', 0):.1f}%")
    print(f"SDR@4.0: {metrics.get('SDR@4.0', 0):.1f}%")
    print(f"SDR@10.0: {metrics.get('SDR@10.0', 0):.1f}%")

    print("\n各標記點誤差:")
    for name, values in metrics["per_landmark"].items():
        print(f"  {name}: {values['mean']:.2f} +/- {values['std']:.2f}")

    # 保存結果
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 移除 predictions 以減小文件大小（可選）
        save_metrics = {k: v for k, v in metrics.items() if k != "predictions"}
        save_metrics["num_samples"] = len(dataset)

        with open(output_path, "w") as f:
            json.dump(save_metrics, f, indent=2)

        print(f"\n結果已保存到: {output_path}")


if __name__ == "__main__":
    main()
