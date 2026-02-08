"""訓練腳本"""
import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from pathlib import Path
import json
import numpy as np

from config.config import Config
from data.dataset import create_data_loaders
from models.center_net import build_model
from utils.device import get_device
from utils.metrics import MetricsAggregator
from utils.losses import get_loss_function


class EarlyStopping:
    """早停機制"""

    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

        return self.early_stop


class Trainer:
    """訓練器"""

    def __init__(self, config: Config):
        self.config = config
        self.device = get_device(config.device)
        print(f"使用設備: {self.device}")

        # 建立模型
        self.model = build_model(config).to(self.device)

        # 損失函數（使用 AdaptiveWingLoss 對小誤差更敏感）
        self.criterion = get_loss_function("awing")

        # 優化器
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # 學習率調度器
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=config.epochs
        )

        # 早停
        self.early_stopping = EarlyStopping(patience=config.early_stopping_patience)

        # 建立數據加載器
        self.train_loader, self.val_loader, self.test_loader = create_data_loaders(
            config, num_workers=0
        )

        # 模型保存路徑
        self.save_dir = Path(config.model_save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 訓練歷史
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_mre": [],
            "learning_rate": [],
        }

    def train_epoch(self) -> float:
        """訓練一個 epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc="Training")
        for batch in pbar:
            images = batch["image"].to(self.device)
            heatmaps = batch["heatmaps"].to(self.device)

            # 前向傳播
            pred_heatmaps = self.model(images)
            loss = self.criterion(pred_heatmaps, heatmaps)

            # 反向傳播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / num_batches

    def validate(self) -> tuple:
        """驗證"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        metrics_agg = MetricsAggregator()

        with torch.no_grad():
            for batch in self.val_loader:
                images = batch["image"].to(self.device)
                heatmaps = batch["heatmaps"].to(self.device)
                landmarks = batch["landmarks"]

                # 前向傳播
                pred_heatmaps = self.model(images)
                loss = self.criterion(pred_heatmaps, heatmaps)

                total_loss += loss.item()
                num_batches += 1

                # 解碼座標並計算指標
                pred_coords = self.model.get_landmarks(pred_heatmaps, method="weighted")

                # 轉換到相同座標系
                scale = self.config.input_size[0] / self.config.heatmap_size[0]
                pred_coords_scaled = pred_coords.cpu().numpy() * scale

                metrics_agg.update(
                    pred_coords_scaled, landmarks.numpy()
                )

        val_loss = total_loss / num_batches
        metrics = metrics_agg.compute()

        return val_loss, metrics

    def train(self):
        """完整訓練流程"""
        best_val_loss = float("inf")
        best_epoch = 0

        print(f"開始訓練，共 {self.config.epochs} 個 epoch")
        print(f"訓練集: {len(self.train_loader.dataset)} 樣本")
        print(f"驗證集: {len(self.val_loader.dataset)} 樣本")
        print(f"測試集: {len(self.test_loader.dataset)} 樣本")

        for epoch in range(1, self.config.epochs + 1):
            print(f"\n--- Epoch {epoch}/{self.config.epochs} ---")

            # 訓練
            train_loss = self.train_epoch()

            # 驗證
            val_loss, val_metrics = self.validate()

            # 更新學習率
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]

            # 記錄歷史
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_mre"].append(val_metrics["MRE"])
            self.history["learning_rate"].append(current_lr)

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}, MRE: {val_metrics['MRE']:.2f} pixels")
            print(f"SDR@2.0: {val_metrics.get('SDR@2.0', 0):.1f}%, SDR@4.0: {val_metrics.get('SDR@4.0', 0):.1f}%")

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                self.save_checkpoint("best_model.pth", epoch, val_loss, val_metrics)
                print(">>> 保存最佳模型")

            # 早停檢查
            if self.early_stopping(val_loss):
                print(f"\n早停於 epoch {epoch}")
                break

        print(f"\n訓練完成！最佳 epoch: {best_epoch}, 最佳驗證 loss: {best_val_loss:.4f}")

        # 保存最終模型
        self.save_checkpoint("final_model.pth", epoch, val_loss, val_metrics)

        # 保存訓練歷史
        self.save_history()

        return self.history

    def save_checkpoint(
        self, filename: str, epoch: int, val_loss: float, metrics: dict
    ):
        """保存檢查點"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "metrics": metrics,
            "config": {
                "backbone": self.config.backbone,
                "num_landmarks": self.config.num_landmarks,
                "input_size": self.config.input_size,
                "heatmap_size": self.config.heatmap_size,
            },
        }
        torch.save(checkpoint, self.save_dir / filename)

    def save_history(self):
        """保存訓練歷史"""
        history_path = self.save_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

    def evaluate(self) -> dict:
        """在測試集上評估"""
        print("\n評估測試集...")
        self.model.eval()

        metrics_agg = MetricsAggregator()

        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Evaluating"):
                images = batch["image"].to(self.device)
                landmarks = batch["landmarks"]

                pred_heatmaps = self.model(images)
                pred_coords = self.model.get_landmarks(pred_heatmaps, method="weighted")

                scale = self.config.input_size[0] / self.config.heatmap_size[0]
                pred_coords_scaled = pred_coords.cpu().numpy() * scale

                metrics_agg.update(pred_coords_scaled, landmarks.numpy())

        metrics = metrics_agg.compute()

        print("\n=== 測試集結果 ===")
        print(f"MRE: {metrics['MRE']:.2f} +/- {metrics['MRE_std']:.2f} pixels")
        print(f"SDR@2.0: {metrics.get('SDR@2.0', 0):.1f}%")
        print(f"SDR@4.0: {metrics.get('SDR@4.0', 0):.1f}%")
        print(f"SDR@10.0: {metrics.get('SDR@10.0', 0):.1f}%")

        print("\n各標記點誤差:")
        for name, values in metrics["per_landmark"].items():
            print(f"  {name}: {values['mean']:.2f} +/- {values['std']:.2f}")

        return metrics


def main():
    parser = argparse.ArgumentParser(description="訓練 Center Detection 模型")
    parser.add_argument("--epochs", type=int, default=None, help="訓練 epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="批次大小")
    parser.add_argument("--lr", type=float, default=None, help="學習率")
    parser.add_argument("--backbone", type=str, default=None, help="Backbone 類型")
    parser.add_argument("--no-pretrained", action="store_true", help="不使用預訓練權重")
    args = parser.parse_args()

    # 載入配置
    config = Config()

    # 覆蓋配置
    if args.epochs:
        config.epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr
    if args.backbone:
        config.backbone = args.backbone
    if args.no_pretrained:
        config.pretrained = False

    # 開始訓練
    trainer = Trainer(config)
    trainer.train()

    # 評估
    trainer.evaluate()


if __name__ == "__main__":
    main()
