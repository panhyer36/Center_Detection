"""診斷腳本 - 檢查數據和模型問題"""
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from config.config import Config
from data.dataset import SpineCenterDataset
from data.preprocessing import MRIPreprocessor
from utils.heatmap import HeatmapGenerator
import glob


def diagnose_data():
    """診斷數據問題"""
    print("=" * 60)
    print("數據診斷")
    print("=" * 60)

    config = Config()

    # 1. 檢查原始數據
    print("\n1. 原始數據檢查")
    data_path = config.get_modality_path("Sagittal_T1")
    labels_path = config.get_labels_path("Sagittal_T1")

    nifti_files = sorted(glob.glob(str(data_path / "*.nii.gz")))
    label_files = sorted(glob.glob(str(labels_path / "*.csv")))

    print(f"   NIfTI 文件數: {len(nifti_files)}")
    print(f"   標注文件數: {len(label_files)}")

    # 2. 檢查座標範圍
    print("\n2. 座標範圍檢查")
    preprocessor = MRIPreprocessor(target_size=config.input_size)

    all_orig_coords = []
    all_scaled_coords = []
    all_orig_sizes = []

    for nf in nifti_files[:10]:  # 只檢查前 10 個
        stem = Path(nf).stem.replace(".nii", "")
        label_path = None
        for lf in label_files:
            if stem in Path(lf).stem:
                label_path = lf
                break

        if label_path:
            result = preprocessor.preprocess(nf, label_path)
            all_orig_coords.append(result["canvas_coords"])  # 使用 canvas 座標
            all_scaled_coords.append(result["scaled_coords"])
            all_orig_sizes.append(result["original_2d_size"])

    all_orig_coords = np.vstack(all_orig_coords)
    all_scaled_coords = np.vstack(all_scaled_coords)

    print(f"   原始座標範圍:")
    print(f"     X: [{all_orig_coords[:, 0].min():.0f}, {all_orig_coords[:, 0].max():.0f}]")
    print(f"     Y: [{all_orig_coords[:, 1].min():.0f}, {all_orig_coords[:, 1].max():.0f}]")
    print(f"   縮放後座標範圍 (目標: 0-256):")
    print(f"     X: [{all_scaled_coords[:, 0].min():.0f}, {all_scaled_coords[:, 0].max():.0f}]")
    print(f"     Y: [{all_scaled_coords[:, 1].min():.0f}, {all_scaled_coords[:, 1].max():.0f}]")
    print(f"   原始圖像尺寸: {set(all_orig_sizes)}")

    # 3. 檢查 Dataset
    print("\n3. Dataset 檢查")
    dataset = SpineCenterDataset(
        data_root=config.data_root,
        modality="Sagittal_T1",
        target_size=config.input_size,
        heatmap_size=config.heatmap_size,
        sigma=config.sigma,
        transform=None,
        split="train",
    )

    print(f"   訓練集大小: {len(dataset)}")

    # 4. 檢查 Heatmap 生成
    print("\n4. Heatmap 生成檢查")
    sample = dataset[0]

    image = sample["image"].numpy()[0]
    heatmaps = sample["heatmaps"].numpy()
    landmarks = sample["landmarks"].numpy()

    print(f"   圖像形狀: {image.shape}")
    print(f"   Heatmaps 形狀: {heatmaps.shape}")
    print(f"   標記點座標 (縮放後):")
    for i, (x, y) in enumerate(landmarks):
        print(f"     L{i+1}: ({x:.1f}, {y:.1f})")

    # 5. 檢查 Heatmap 峰值
    print("\n5. Heatmap 峰值檢查")
    for i in range(5):
        hm = heatmaps[i]
        max_val = hm.max()
        max_idx = np.unravel_index(hm.argmax(), hm.shape)

        # 期望的峰值位置
        expected_x = landmarks[i, 0] * (config.heatmap_size[0] / config.input_size[0])
        expected_y = landmarks[i, 1] * (config.heatmap_size[1] / config.input_size[1])

        actual_x = max_idx[1]
        actual_y = max_idx[0]

        error = np.sqrt((expected_x - actual_x) ** 2 + (expected_y - actual_y) ** 2)

        print(f"   L{i+1}: 峰值={max_val:.4f}, 位置=({actual_x}, {actual_y}), 期望=({expected_x:.1f}, {expected_y:.1f}), 誤差={error:.1f}")

    # 6. 可視化
    print("\n6. 生成診斷圖像")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 原圖 + 標記點
    axes[0, 0].imshow(image, cmap="gray")
    for i, (x, y) in enumerate(landmarks):
        axes[0, 0].scatter(x, y, c="red", s=100, marker="o")
        axes[0, 0].annotate(f"L{i+1}", (x + 5, y - 5), color="red")
    axes[0, 0].set_title(f"Image with Landmarks\nSize: {image.shape}")
    axes[0, 0].axis("off")

    # 合併的 Heatmap
    combined_hm = heatmaps.max(axis=0)
    axes[0, 1].imshow(combined_hm, cmap="hot")
    axes[0, 1].set_title(f"Combined Heatmap\nSigma: {config.sigma}")
    axes[0, 1].axis("off")

    # 圖像疊加 Heatmap
    axes[0, 2].imshow(image, cmap="gray")
    # Resize heatmap to match image
    from scipy.ndimage import zoom
    hm_resized = zoom(combined_hm, config.input_size[0] / config.heatmap_size[0])
    axes[0, 2].imshow(hm_resized, cmap="hot", alpha=0.5)
    axes[0, 2].set_title("Image + Heatmap Overlay")
    axes[0, 2].axis("off")

    # 單獨的 Heatmaps
    for i in range(3):
        axes[1, i].imshow(heatmaps[i], cmap="hot")
        axes[1, i].set_title(f"L{i+1} Heatmap")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig("diagnosis_result.png", dpi=150)
    print("   已保存: diagnosis_result.png")
    plt.show()

    # 7. 建議
    print("\n" + "=" * 60)
    print("診斷建議")
    print("=" * 60)

    # 檢查座標是否在合理範圍內
    if all_scaled_coords[:, 0].max() > 256 or all_scaled_coords[:, 1].max() > 256:
        print("   [警告] 座標超出圖像範圍！")
    else:
        print("   [OK] 座標在合理範圍內")

    # 檢查 heatmap 峰值
    avg_peak = np.mean([heatmaps[i].max() for i in range(5)])
    if avg_peak < 0.9:
        print(f"   [警告] Heatmap 峰值偏低 ({avg_peak:.2f})，可能 sigma 設置有問題")
    else:
        print(f"   [OK] Heatmap 峰值正常 ({avg_peak:.2f})")

    # 檢查標記點分布
    center = np.array([128, 128])
    avg_dist_from_center = np.mean(np.sqrt(np.sum((landmarks - center) ** 2, axis=1)))
    print(f"   標記點平均距離中心: {avg_dist_from_center:.1f} pixels")

    if avg_dist_from_center < 50:
        print("   [警告] 標記點過於集中在圖像中心，可能導致模型收斂到平均位置")


def test_model_gradient():
    """測試模型梯度是否正常"""
    print("\n" + "=" * 60)
    print("模型梯度測試")
    print("=" * 60)

    from models.center_net import build_model
    from utils.device import get_device
    from utils.losses import get_loss_function

    config = Config()
    device = get_device(config.device)

    model = build_model(config).to(device)

    # 創建假數據
    x = torch.randn(2, 1, 256, 256, device=device, requires_grad=True)

    # 創建目標 heatmap
    target = torch.zeros(2, 5, 64, 64, device=device)
    # 在不同位置設置峰值
    for b in range(2):
        for i in range(5):
            y_pos = 10 + i * 10
            x_pos = 20 + i * 8
            target[b, i, y_pos, x_pos] = 1.0
            # 添加 Gaussian
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    if 0 <= y_pos + dy < 64 and 0 <= x_pos + dx < 64:
                        dist = (dy ** 2 + dx ** 2) ** 0.5
                        target[b, i, y_pos + dy, x_pos + dx] = max(
                            target[b, i, y_pos + dy, x_pos + dx],
                            np.exp(-dist ** 2 / (2 * 4 ** 2))
                        )

    # 前向傳播
    pred = model(x)
    print(f"   輸出形狀: {pred.shape}")
    print(f"   輸出範圍: [{pred.min().item():.4f}, {pred.max().item():.4f}]")

    # 計算損失
    criterion = get_loss_function("weighted_mse")
    loss = criterion(pred, target)
    print(f"   損失值: {loss.item():.4f}")

    # 反向傳播
    loss.backward()

    # 檢查梯度
    total_grad = 0
    zero_grad_count = 0
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            total_grad += grad_norm
            if grad_norm == 0:
                zero_grad_count += 1

    print(f"   總梯度範數: {total_grad:.4f}")
    print(f"   零梯度參數數: {zero_grad_count}")

    if total_grad < 0.01:
        print("   [警告] 梯度過小，可能存在梯度消失問題")
    else:
        print("   [OK] 梯度正常")


if __name__ == "__main__":
    diagnose_data()
    test_model_gradient()
