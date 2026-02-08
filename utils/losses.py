"""損失函數模組"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for Heatmap Regression
    對峰值位置給予更高權重，解決類別不平衡問題
    """

    def __init__(self, alpha: float = 2.0, beta: float = 4.0):
        """
        Args:
            alpha: 正樣本的 focal 參數
            beta: 負樣本的 focal 參數
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, N, H, W) 預測 heatmap
            target: (B, N, H, W) 目標 heatmap

        Returns:
            torch.Tensor: 損失值
        """
        # 確保預測值在有效範圍內
        pred = torch.clamp(pred, min=1e-6, max=1 - 1e-6)

        # 正樣本（峰值附近）
        pos_mask = target.ge(0.01)  # target >= 0.01 視為正樣本
        neg_mask = target.lt(0.01)  # target < 0.01 視為負樣本

        # 正樣本損失
        pos_loss = -torch.pow(1 - pred, self.alpha) * torch.log(pred) * target
        pos_loss = pos_loss[pos_mask].sum()

        # 負樣本損失
        neg_loss = -torch.pow(1 - target, self.beta) * torch.pow(pred, self.alpha) * torch.log(1 - pred)
        neg_loss = neg_loss[neg_mask].sum()

        # 正規化
        num_pos = pos_mask.float().sum()
        if num_pos == 0:
            return neg_loss
        else:
            return (pos_loss + neg_loss) / num_pos


class AdaptiveWingLoss(nn.Module):
    """
    Adaptive Wing Loss for Heatmap Regression
    論文: Adaptive Wing Loss for Robust Face Alignment via Heatmap Regression
    """

    def __init__(
        self,
        omega: float = 14.0,
        theta: float = 0.5,
        epsilon: float = 1.0,
        alpha: float = 2.1,
    ):
        super().__init__()
        self.omega = omega
        self.theta = theta
        self.epsilon = epsilon
        self.alpha = alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, N, H, W) 預測 heatmap
            target: (B, N, H, W) 目標 heatmap

        Returns:
            torch.Tensor: 損失值
        """
        delta = (target - pred).abs()

        # Wing loss 的參數
        A = self.omega * (
            1 / (1 + torch.pow(self.theta / self.epsilon, self.alpha - target))
        ) * (self.alpha - target) * torch.pow(
            self.theta / self.epsilon, self.alpha - target - 1
        ) / self.epsilon

        C = self.theta * A - self.omega * torch.log(
            1 + torch.pow(self.theta / self.epsilon, self.alpha - target)
        )

        # 分段函數
        loss = torch.where(
            delta < self.theta,
            self.omega
            * torch.log(
                1 + torch.pow(delta / self.epsilon, self.alpha - target)
            ),
            A * delta - C,
        )

        return loss.mean()


class WeightedMSELoss(nn.Module):
    """
    加權 MSE Loss
    對峰值區域給予更高權重
    """

    def __init__(self, peak_weight: float = 10.0, threshold: float = 0.5):
        """
        Args:
            peak_weight: 峰值區域的權重倍數
            threshold: 判定為峰值的閾值
        """
        super().__init__()
        self.peak_weight = peak_weight
        self.threshold = threshold

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, N, H, W) 預測 heatmap
            target: (B, N, H, W) 目標 heatmap

        Returns:
            torch.Tensor: 損失值
        """
        # 計算權重圖
        weights = torch.ones_like(target)
        peak_mask = target > self.threshold
        weights[peak_mask] = self.peak_weight

        # 加權 MSE
        loss = weights * (pred - target) ** 2

        return loss.mean()


class CombinedLoss(nn.Module):
    """
    組合損失函數
    MSE + L1 + 峰值損失
    """

    def __init__(
        self,
        mse_weight: float = 1.0,
        l1_weight: float = 0.5,
        peak_weight: float = 2.0,
    ):
        super().__init__()
        self.mse_weight = mse_weight
        self.l1_weight = l1_weight
        self.peak_weight = peak_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # MSE Loss
        mse_loss = F.mse_loss(pred, target)

        # L1 Loss
        l1_loss = F.l1_loss(pred, target)

        # 峰值損失：確保預測的最大值位置接近真實峰值
        batch_size, num_landmarks, h, w = pred.shape

        peak_loss = 0.0
        for b in range(batch_size):
            for n in range(num_landmarks):
                # 真實峰值位置
                target_hm = target[b, n]
                target_max_idx = target_hm.argmax()
                target_y = target_max_idx // w
                target_x = target_max_idx % w

                # 預測峰值位置
                pred_hm = pred[b, n]
                pred_max_idx = pred_hm.argmax()
                pred_y = pred_max_idx // w
                pred_x = pred_max_idx % w

                # 位置誤差
                dist = torch.sqrt(
                    (target_x - pred_x).float() ** 2 + (target_y - pred_y).float() ** 2
                )
                peak_loss += dist

        peak_loss = peak_loss / (batch_size * num_landmarks)

        total_loss = (
            self.mse_weight * mse_loss
            + self.l1_weight * l1_loss
            + self.peak_weight * peak_loss / h  # 正規化
        )

        return total_loss


def get_loss_function(loss_type: str = "focal") -> nn.Module:
    """
    獲取損失函數

    Args:
        loss_type: 損失函數類型 ("mse", "focal", "awing", "weighted_mse", "combined")

    Returns:
        nn.Module: 損失函數
    """
    if loss_type == "mse":
        return nn.MSELoss()
    elif loss_type == "focal":
        return FocalLoss()
    elif loss_type == "awing":
        return AdaptiveWingLoss()
    elif loss_type == "weighted_mse":
        return WeightedMSELoss()
    elif loss_type == "combined":
        return CombinedLoss()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
