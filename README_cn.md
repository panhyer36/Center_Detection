# MRI Lumbar Spine Center Detection

基於深度學習的 MRI 腰椎椎體中心點檢測系統，使用 Heatmap Regression 方法精確定位 L1-L5 五個椎體的中心位置。

## 目錄

- [專案概述](#專案概述)
- [性能指標](#性能指標)
- [安裝說明](#安裝說明)
- [專案結構](#專案結構)
- [快速開始](#快速開始)
- [模型架構](#模型架構)
- [數據處理](#數據處理)
- [訓練流程](#訓練流程)
- [評估指標](#評估指標)
- [推論使用](#推論使用)
- [配置選項](#配置選項)
- [測試](#測試)
- [技術細節](#技術細節)

---

## 專案概述

本專案實現了一個端到端的 MRI 腰椎椎體中心點檢測系統，主要特點：

- **任務目標**：檢測 MRI 影像中 L1-L5 五個腰椎椎體的中心座標
- **方法**：Heatmap Regression（熱力圖回歸）
- **輸入**：NIfTI 格式 (.nii.gz) 的 MRI 影像
- **輸出**：五個椎體中心點的 (x, y) 像素座標
- **支援模態**：Sagittal T1、Sagittal T1 FLAIR、Sagittal T2

### 工作流程

```
NIfTI 影像 (.nii.gz)
     ↓
提取 Z 軸中間切片 (Axial 視圖)
     ↓
Resize 至 320×320
     ↓
ResNet34 Encoder（特徵提取）
     ↓
Upsampling Decoder（上採樣解碼）
     ↓
5 通道 Heatmap (160×160)
     ↓
Weighted Average 解碼
     ↓
L1-L5 座標輸出
```

---

## 性能指標

### 最終訓練結果

| 指標 | 數值 |
|------|------|
| 訓練 Epochs | 265 (早停) |
| 最佳 Epoch | 250 |
| 最佳驗證 Loss | 0.0009 |
| 測試集 MRE | **1.37 ± 1.05 pixels** |
| SDR@2.0 | 78.2% |
| SDR@4.0 | 97.6% |
| SDR@10.0 | 100.0% |

### 各椎體檢測誤差

| 椎體 | 平均誤差 (pixels) |
|------|------------------|
| L1 | 1.39 ± 0.94 |
| L2 | 1.44 ± 0.99 |
| L3 | 1.36 ± 1.15 |
| L4 | 1.39 ± 1.29 |
| L5 | 1.28 ± 0.83 |

### 訓練曲線特點

- **收斂穩定**：訓練損失從 2.21 穩定下降至 0.0003
- **無過擬合**：驗證損失與訓練損失趨勢一致
- **學習率調度**：Cosine Annealing 從 1e-4 逐步衰減至 5.4e-5
- **早停機制**：patience=15，在 epoch 265 觸發

---

## 安裝說明

### 系統需求

- Python >= 3.9
- PyTorch >= 2.0.0
- 支援設備：Apple Silicon (MPS)、NVIDIA GPU (CUDA)、CPU

### 安裝步驟

```bash
# 1. 克隆專案
git clone <repository-url>
cd Center_Detection

# 2. 建立虛擬環境（推薦）
python -m venv venv
source venv/bin/activate  # Linux/macOS
# 或 venv\Scripts\activate  # Windows

# 3. 安裝依賴
pip install -r requirements.txt
```

### 依賴套件

```
torch>=2.0.0
torchvision>=0.15.0
nibabel>=5.0.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
scipy>=1.11.0
matplotlib>=3.7.0
tqdm>=4.65.0
pytest>=7.4.0
```

---

## 專案結構

```
Center_Detection/
├── README.md                    # 專案說明文件
├── CLAUDE.md                    # Claude Code 開發指導
├── requirements.txt             # Python 依賴
│
├── main.py                      # 主程式入口
├── train.py                     # 訓練腳本
├── evaluate.py                  # 評估腳本
├── inference.py                 # 推論腳本
├── diagnose.py                  # 數據診斷工具
│
├── config/                      # 配置模組
│   ├── __init__.py
│   └── config.py               # 集中配置管理 (Config dataclass)
│
├── models/                      # 模型模組
│   ├── __init__.py
│   ├── center_net.py           # CenterDetectionNet 主模型
│   ├── backbone.py             # ResNet18/34 編碼器
│   └── head.py                 # HeatmapHead 解碼器
│
├── data/                        # 數據模組
│   ├── __init__.py
│   ├── preprocessing.py        # NIfTI 載入、切片提取、座標轉換
│   ├── dataset.py              # SpineCenterDataset 數據集
│   └── transforms.py           # 數據增強變換
│
├── utils/                       # 工具模組
│   ├── __init__.py
│   ├── device.py               # 跨平台設備管理 (MPS/CUDA/CPU)
│   ├── heatmap.py              # Heatmap 生成與解碼
│   ├── losses.py               # 損失函數 (AWing/Focal/WeightedMSE)
│   ├── metrics.py              # 評估指標 (MRE/SDR)
│   └── visualization.py        # 可視化工具
│
├── tests/                       # 測試模組 (TDD)
│   ├── __init__.py
│   ├── test_preprocessing.py   # 前處理測試
│   ├── test_dataset.py         # 數據集測試
│   ├── test_heatmap.py         # Heatmap 生成測試
│   ├── test_model.py           # 模型測試
│   └── test_metrics.py         # 指標測試
│
└── Model/                       # 訓練輸出
    ├── best_model.pth          # 最佳模型權重 (~284 MB)
    ├── final_model.pth         # 最終模型權重 (~284 MB)
    └── training_history.json   # 訓練歷史記錄
```

---

## 快速開始

### 訓練模型

```bash
# 使用預設配置訓練
python train.py

# 自訂訓練參數
python train.py --epochs 100 --batch-size 16 --lr 5e-5

# 使用不同的 backbone
python train.py --backbone resnet18

# 不使用預訓練權重
python train.py --no-pretrained
```

### 評估模型

```bash
# 評估最佳模型
python evaluate.py --checkpoint Model/best_model.pth
```

### 推論單張影像

```bash
# 基本推論
python inference.py path/to/image.nii.gz

# 指定檢查點並保存結果
python inference.py path/to/image.nii.gz \
    --checkpoint Model/best_model.pth \
    --output result.png

# 同時顯示熱力圖
python inference.py path/to/image.nii.gz --show-heatmaps
```

### 診斷數據

```bash
# 檢查數據和座標轉換
python diagnose.py
```

---

## 模型架構

### 整體架構：Encoder-Decoder

```
輸入: (B, 1, 320, 320) 灰度 MRI 影像
         ↓
┌─────────────────────────────────────┐
│         ResNet34 Backbone           │
├─────────────────────────────────────┤
│ conv1 (7×7, stride=2)  → 160×160    │
│ layer1 (64 ch)         → 80×80      │
│ layer2 (128 ch)        → 40×40      │
│ layer3 (256 ch)        → 20×20      │
│ layer4 (512 ch)        → 10×10      │
└─────────────────────────────────────┘
         ↓
┌─────────────────────────────────────┐
│          HeatmapHead                │
├─────────────────────────────────────┤
│ up1: 512→256 ch @ 20×20             │
│ up2: 256→128 ch @ 40×40             │
│ up3: 128→64 ch  @ 80×80             │
│ up4: 64→64 ch   @ 160×160           │
│ final_conv: 64→5 ch                 │
│ sigmoid activation                  │
└─────────────────────────────────────┘
         ↓
輸出: (B, 5, 160, 160) Heatmaps
         ↓
    Weighted Average 解碼
         ↓
輸出: (B, 5, 2) 座標 [L1-L5 的 (x, y)]
```

### 關鍵設計

| 組件 | 實現 | 說明 |
|------|------|------|
| **Backbone** | ResNet34 (ImageNet 預訓練) | 強大的特徵提取能力 |
| **單通道適配** | conv1 權重平均初始化 | 充分利用預訓練，適應 MRI 灰度圖 |
| **上採樣** | 雙線性插值 + 卷積 | 漸進式恢復空間解析度 |
| **輸出激活** | Sigmoid | 將輸出限制在 [0, 1] 範圍 |
| **座標解碼** | Weighted Average | 亞像素精度，優於簡單 argmax |

### 座標解碼方式

**Weighted Average（推薦）**：
```python
# 過濾低值區域（< threshold × max_value）
mask = heatmap > threshold * max_val
weights = heatmap[mask]

# 加權平均計算座標
x = (xx[mask] * weights).sum() / weights.sum()
y = (yy[mask] * weights).sum() / weights.sum()
```

**Argmax（快速但精度較低）**：
```python
flat_idx = heatmap.argmax()
y, x = flat_idx // W, flat_idx % W
```

---

## 數據處理

### NIfTI 影像處理流程

```
原始 NIfTI (.nii.gz)
  維度: (X, Y, Z) 如 (320, 320, 15)
         ↓
提取 Z 軸中間切片
  slice_idx = Z // 2
         ↓
Rot90 旋轉
  將影像旋轉至正確方向
         ↓
Resize 至目標尺寸
  (320, 320) → 可配置
         ↓
正規化至 [0, 1]
```

### 座標轉換公式

```python
# 原始座標 → 畫布座標
canvas_x = x
canvas_y = height - 1 - y

# 畫布座標 → Heatmap 座標
heatmap_x = canvas_x * (heatmap_size / input_size)
heatmap_y = canvas_y * (heatmap_size / input_size)
```

### 標注格式

CSV 格式 (`Labels/xxx.csv`)：
```csv
label,x,y,z
L1,160.5,280.3,7
L2,162.1,245.8,7
L3,163.2,210.4,7
L4,165.0,175.2,7
L5,168.3,140.1,7
```

- 標籤自動按 L1→L5 順序排序
- z 座標用於驗證切片位置

---

## 訓練流程

### 訓練配置

| 參數 | 數值 | 說明 |
|------|------|------|
| Batch Size | 8 | 批次大小 |
| Learning Rate | 1e-4 | 初始學習率 |
| Weight Decay | 1e-4 | L2 正則化 |
| Epochs | 500 | 最大訓練輪數 |
| Early Stopping | 15 | 耐心參數 |
| Optimizer | AdamW | 優化器 |
| Scheduler | CosineAnnealingLR | 學習率調度 |
| Loss Function | AdaptiveWingLoss | 對小誤差更敏感 |

### 數據分割

| 集合 | 比例 |
|------|------|
| 訓練集 | 80% |
| 驗證集 | 10% |
| 測試集 | 10% |

### 損失函數選項

| 損失函數 | 用途 | 特點 |
|---------|------|------|
| `awing` | **預設** | Adaptive Wing Loss，對小誤差更敏感 |
| `focal` | 峰值強調 | 解決類別不平衡，強調峰值位置 |
| `weighted_mse` | 區域加權 | 峰值區域權重 10.0，背景權重 1.0 |
| `mse` | 基礎 | 標準 Mean Squared Error |
| `combined` | 組合 | MSE + L1 + 峰值距離 |

### 訓練輸出

訓練完成後生成：

1. **Model/best_model.pth** - 驗證損失最低的模型
2. **Model/final_model.pth** - 最後一個 epoch 的模型
3. **Model/training_history.json** - 完整訓練歷史

---

## 評估指標

### 主要指標

**MRE (Mean Radial Error)**：
- 預測座標與真實座標的平均歐氏距離
- 單位：像素 (pixels) 或毫米 (mm)

**SDR (Successful Detection Rate)**：
- 誤差小於閾值的檢測比例
- 常用閾值：2.0、4.0、10.0 pixels

### 指標計算

```python
# 歐氏距離
distance = sqrt((pred_x - gt_x)² + (pred_y - gt_y)²)

# MRE
MRE = mean(all_distances)

# SDR@threshold
SDR = count(distance < threshold) / total * 100%
```

### 評估輸出示例

```
=== 測試集結果 ===
MRE: 1.37 +/- 1.05 pixels
SDR@2.0: 78.2%
SDR@4.0: 97.6%
SDR@10.0: 100.0%

各標記點誤差:
  L1: 1.39 +/- 0.94
  L2: 1.44 +/- 0.99
  L3: 1.36 +/- 1.15
  L4: 1.39 +/- 1.29
  L5: 1.28 +/- 0.83
```

---

## 推論使用

### 命令行參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `image_path` | NIfTI 影像路徑 | 必需 |
| `--checkpoint` | 模型檢查點路徑 | `Model/best_model.pth` |
| `--output` | 輸出圖像路徑 | None（不保存） |
| `--show-heatmaps` | 顯示熱力圖 | False |

### 使用範例

```bash
# 基本推論
python inference.py /path/to/spine_mri.nii.gz

# 完整選項
python inference.py /path/to/spine_mri.nii.gz \
    --checkpoint Model/best_model.pth \
    --output predictions/result.png \
    --show-heatmaps
```

### Python API 使用

```python
from inference import load_model, predict_single_image

# 載入模型
model, config, device = load_model("Model/best_model.pth")

# 推論
results = predict_single_image(
    model,
    "/path/to/image.nii.gz",
    config,
    device
)

# 結果格式
# {
#     "original_size": (320, 320),
#     "landmarks": {
#         "L1": (x1, y1),
#         "L2": (x2, y2),
#         ...
#     }
# }
```

---

## 配置選項

### Config 類完整參數

```python
from config import Config

cfg = Config()

# 數據路徑
cfg.data_root          # 數據根目錄
cfg.model_save_dir     # 模型保存目錄 (./Model)
cfg.modalities         # 支援模態列表

# 圖像處理
cfg.input_size         # 輸入尺寸 (320, 320)
cfg.heatmap_size       # Heatmap 尺寸 (160, 160)
cfg.sigma              # Gaussian sigma (2.0)

# 標記點
cfg.num_landmarks      # 標記點數量 (5)
cfg.landmark_names     # 標記點名稱 ["L1", "L2", "L3", "L4", "L5"]

# 訓練參數
cfg.batch_size         # 批次大小 (8)
cfg.learning_rate      # 學習率 (1e-4)
cfg.weight_decay       # 權重衰減 (1e-4)
cfg.epochs             # 最大 epochs (500)
cfg.early_stopping_patience  # 早停耐心 (15)

# 數據分割
cfg.train_ratio        # 訓練集比例 (0.8)
cfg.val_ratio          # 驗證集比例 (0.1)
cfg.test_ratio         # 測試集比例 (0.1)
cfg.random_seed        # 隨機種子 (42)

# 模型
cfg.backbone           # Backbone 類型 ("resnet34")
cfg.pretrained         # 使用預訓練 (True)
cfg.device             # 設備 ("auto")
```

### 設備自動選擇

優先級：MPS (Apple Silicon) > CUDA > CPU

```python
from utils import get_device, get_device_info

# 自動選擇最佳設備
device = get_device()  # 或 get_device("auto")

# 強制使用特定設備
device = get_device("cuda")  # 或 "mps", "cpu"

# 獲取設備資訊
info = get_device_info()
# {"mps_available": True, "cuda_available": False, ...}
```

---

## 測試

本專案遵循 TDD（測試驅動開發）原則，提供完整的測試覆蓋。

### 運行測試

```bash
# 運行所有測試
python -m pytest tests/ -v

# 運行特定測試檔案
python -m pytest tests/test_preprocessing.py -v
python -m pytest tests/test_dataset.py -v
python -m pytest tests/test_model.py -v
python -m pytest tests/test_heatmap.py -v
python -m pytest tests/test_metrics.py -v

# 運行單一測試
python -m pytest tests/test_preprocessing.py::TestMRIPreprocessor::test_load_labels_format -v

# 顯示覆蓋率
python -m pytest tests/ -v --cov=.
```

### 測試模組說明

| 測試檔案 | 測試內容 |
|---------|---------|
| `test_preprocessing.py` | NIfTI 載入、切片提取、座標轉換 |
| `test_dataset.py` | 數據集類、數據增強、批次載入 |
| `test_model.py` | 模型結構、前向傳播、座標解碼 |
| `test_heatmap.py` | Heatmap 生成、解碼方法 |
| `test_metrics.py` | MRE、SDR 計算正確性 |

---

## 技術細節

### Heatmap 生成

使用 2D 高斯分佈生成每個標記點的熱力圖：

```python
heatmap[y, x] = exp(-(((x - cx)² + (y - cy)²) / (2 * sigma²)))
```

- `sigma = 2.0`：控制高斯峰值的擴散範圍
- 較小的 sigma 提供更精確的定位，但對標注誤差更敏感

### Adaptive Wing Loss

```python
if |y - ŷ| < theta:
    loss = omega * ln(1 + |y - ŷ|^(alpha-y) / epsilon)
else:
    loss = linear function
```

特點：
- 對小誤差使用非線性函數，更敏感
- 對大誤差使用線性函數，避免異常值主導訓練
- 參數：omega=14.0, theta=0.5, epsilon=1.0, alpha=2.1

### 記憶體優化

- 使用 `torch.no_grad()` 進行推論
- 數據載入使用 `num_workers=0` 避免多進程問題
- 支援批次處理減少記憶體峰值

### 跨平台支援

| 平台 | 設備 | 測試狀態 |
|------|------|---------|
| macOS | MPS (Apple Silicon) | ✅ |
| Linux | CUDA (NVIDIA GPU) | ✅ |
| Windows | CUDA (NVIDIA GPU) | ✅ |
| 通用 | CPU | ✅ |

---

## 授權

本專案僅供研究和教育用途。

