"""可視化模組"""
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Tuple
from pathlib import Path


class Visualizer:
    """可視化工具類"""

    def __init__(
        self,
        landmark_names: Optional[List[str]] = None,
        colors: Optional[List[str]] = None,
    ):
        """
        初始化可視化器

        Args:
            landmark_names: 標記點名稱
            colors: 標記點顏色
        """
        self.landmark_names = landmark_names or ["L1", "L2", "L3", "L4", "L5"]
        self.colors = colors or ["red", "orange", "yellow", "green", "blue"]

    def plot_image_with_landmarks(
        self,
        image: np.ndarray,
        landmarks: np.ndarray,
        title: str = "Image with Landmarks",
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        繪製圖像和標記點

        Args:
            image: (H, W) 圖像
            landmarks: (N, 2) 標記點座標 (x, y)
            title: 標題
            save_path: 保存路徑
            show: 是否顯示
        """
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))

        ax.imshow(image, cmap="gray")

        for i, (x, y) in enumerate(landmarks):
            color = self.colors[i % len(self.colors)]
            label = self.landmark_names[i] if i < len(self.landmark_names) else f"P{i}"

            ax.scatter(x, y, c=color, s=100, marker="o", label=label, edgecolors="white")
            ax.annotate(label, (x + 5, y - 5), color=color, fontsize=10)

        ax.set_title(title)
        ax.legend(loc="upper right")
        ax.axis("off")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_comparison(
        self,
        image: np.ndarray,
        pred_landmarks: np.ndarray,
        gt_landmarks: np.ndarray,
        title: str = "Prediction vs Ground Truth",
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        繪製預測和真實標記點對比

        Args:
            image: (H, W) 圖像
            pred_landmarks: (N, 2) 預測座標
            gt_landmarks: (N, 2) 真實座標
            title: 標題
            save_path: 保存路徑
            show: 是否顯示
        """
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))

        ax.imshow(image, cmap="gray")

        for i in range(len(pred_landmarks)):
            color = self.colors[i % len(self.colors)]
            label = self.landmark_names[i] if i < len(self.landmark_names) else f"P{i}"

            # 真實點（圓形）
            ax.scatter(
                gt_landmarks[i, 0],
                gt_landmarks[i, 1],
                c=color,
                s=150,
                marker="o",
                label=f"{label} (GT)",
                edgecolors="white",
                linewidths=2,
            )

            # 預測點（叉號）
            ax.scatter(
                pred_landmarks[i, 0],
                pred_landmarks[i, 1],
                c=color,
                s=150,
                marker="x",
                label=f"{label} (Pred)",
                linewidths=3,
            )

            # 連線
            ax.plot(
                [gt_landmarks[i, 0], pred_landmarks[i, 0]],
                [gt_landmarks[i, 1], pred_landmarks[i, 1]],
                c=color,
                linestyle="--",
                linewidth=1,
                alpha=0.7,
            )

        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        ax.axis("off")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_heatmaps(
        self,
        image: np.ndarray,
        heatmaps: np.ndarray,
        title: str = "Heatmaps",
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        繪製 Heatmaps

        Args:
            image: (H, W) 圖像
            heatmaps: (N, h, w) heatmaps
            title: 標題
            save_path: 保存路徑
            show: 是否顯示
        """
        n_heatmaps = heatmaps.shape[0]
        n_cols = min(3, n_heatmaps + 1)
        n_rows = (n_heatmaps + n_cols) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
        axes = axes.flatten() if n_rows > 1 or n_cols > 1 else [axes]

        # 原圖
        axes[0].imshow(image, cmap="gray")
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        # 各 Heatmap
        for i in range(n_heatmaps):
            ax = axes[i + 1]
            label = self.landmark_names[i] if i < len(self.landmark_names) else f"P{i}"

            ax.imshow(heatmaps[i], cmap="hot")
            ax.set_title(f"Heatmap: {label}")
            ax.axis("off")

        # 隱藏多餘的子圖
        for j in range(n_heatmaps + 1, len(axes)):
            axes[j].axis("off")

        plt.suptitle(title)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_preprocessing_comparison(
        self,
        original_image: np.ndarray,
        resized_image: np.ndarray,
        original_coords: np.ndarray,
        resized_coords: np.ndarray,
        title: str = "Preprocessing Comparison",
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        繪製前處理對比

        Args:
            original_image: 原始圖像
            resized_image: Resize 後圖像
            original_coords: 原始座標
            resized_coords: Resize 後座標
            title: 標題
            save_path: 保存路徑
            show: 是否顯示
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))

        # 原圖
        axes[0].imshow(original_image, cmap="gray")
        for i, (x, y) in enumerate(original_coords):
            color = self.colors[i % len(self.colors)]
            label = self.landmark_names[i] if i < len(self.landmark_names) else f"P{i}"
            axes[0].scatter(x, y, c=color, s=100, marker="o", edgecolors="white")
            axes[0].annotate(label, (x + 3, y - 3), color=color, fontsize=9)
        axes[0].set_title(f"Original ({original_image.shape[0]}x{original_image.shape[1]})")
        axes[0].axis("off")

        # Resize 後
        axes[1].imshow(resized_image, cmap="gray")
        for i, (x, y) in enumerate(resized_coords):
            color = self.colors[i % len(self.colors)]
            label = self.landmark_names[i] if i < len(self.landmark_names) else f"P{i}"
            axes[1].scatter(x, y, c=color, s=100, marker="o", edgecolors="white")
            axes[1].annotate(label, (x + 3, y - 3), color=color, fontsize=9)
        axes[1].set_title(f"Resized ({resized_image.shape[0]}x{resized_image.shape[1]})")
        axes[1].axis("off")

        plt.suptitle(title)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_training_history(
        self,
        history: dict,
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        繪製訓練歷史

        Args:
            history: 訓練歷史字典
            save_path: 保存路徑
            show: 是否顯示
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Loss
        axes[0, 0].plot(history["train_loss"], label="Train Loss")
        axes[0, 0].plot(history["val_loss"], label="Val Loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Training and Validation Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # MRE
        axes[0, 1].plot(history["val_mre"], label="Val MRE", color="orange")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("MRE (pixels)")
        axes[0, 1].set_title("Validation MRE")
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Learning Rate
        axes[1, 0].plot(history["learning_rate"], color="green")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Learning Rate")
        axes[1, 0].set_title("Learning Rate Schedule")
        axes[1, 0].set_yscale("log")
        axes[1, 0].grid(True)

        # Loss 放大（後半段）
        n_epochs = len(history["train_loss"])
        start = n_epochs // 2
        if start > 0:
            axes[1, 1].plot(
                range(start, n_epochs),
                history["train_loss"][start:],
                label="Train Loss",
            )
            axes[1, 1].plot(
                range(start, n_epochs),
                history["val_loss"][start:],
                label="Val Loss",
            )
            axes[1, 1].set_xlabel("Epoch")
            axes[1, 1].set_ylabel("Loss")
            axes[1, 1].set_title("Loss (Second Half)")
            axes[1, 1].legend()
            axes[1, 1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_error_distribution(
        self,
        errors: List[float],
        landmark_name: Optional[str] = None,
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        繪製誤差分佈

        Args:
            errors: 誤差列表
            landmark_name: 標記點名稱
            save_path: 保存路徑
            show: 是否顯示
        """
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        ax.hist(errors, bins=30, edgecolor="black", alpha=0.7)
        ax.axvline(np.mean(errors), color="red", linestyle="--", label=f"Mean: {np.mean(errors):.2f}")
        ax.axvline(np.median(errors), color="green", linestyle="--", label=f"Median: {np.median(errors):.2f}")

        title = f"Error Distribution"
        if landmark_name:
            title += f" - {landmark_name}"

        ax.set_xlabel("Error (pixels)")
        ax.set_ylabel("Count")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close()
