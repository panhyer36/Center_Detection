# MRI Lumbar Spine Center Detection

A deep learning system for detecting vertebral center points (L1-L5) in MRI lumbar spine images using Heatmap Regression.

[中文版 README](README_cn.md)

## Overview

- **Task**: Detect the center coordinates of five lumbar vertebrae (L1-L5) in MRI images
- **Method**: Heatmap Regression
- **Input**: NIfTI format (.nii.gz) MRI images
- **Output**: (x, y) pixel coordinates for five vertebral centers
- **Supported Modalities**: Sagittal T1, Sagittal T1 FLAIR, Sagittal T2

### Pipeline

```
NIfTI Image (.nii.gz)
     |
Extract mid-Z axial slice
     |
Resize to 320x320
     |
ResNet34 Encoder (feature extraction)
     |
Upsampling Decoder
     |
5-channel Heatmap (160x160)
     |
Weighted Average Decoding
     |
L1-L5 Coordinate Output
```

---

## Performance

### Final Training Results

| Metric | Value |
|--------|-------|
| Training Epochs | 265 (early stopping) |
| Best Epoch | 250 |
| Best Val Loss | 0.0009 |
| Test MRE | **1.37 +/- 1.05 pixels** |
| SDR@2.0 | 78.2% |
| SDR@4.0 | 97.6% |
| SDR@10.0 | 100.0% |

### Per-Vertebra Detection Error

| Vertebra | Mean Error (pixels) |
|----------|-------------------|
| L1 | 1.39 +/- 0.94 |
| L2 | 1.44 +/- 0.99 |
| L3 | 1.36 +/- 1.15 |
| L4 | 1.39 +/- 1.29 |
| L5 | 1.28 +/- 0.83 |

---

## Installation

### Requirements

- Python >= 3.9
- PyTorch >= 2.0.0
- Supported devices: Apple Silicon (MPS), NVIDIA GPU (CUDA), CPU

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd Center_Detection

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Project Structure

```
Center_Detection/
├── README.md                    # Project documentation (English)
├── README_cn.md                 # Project documentation (Chinese)
├── requirements.txt             # Python dependencies
│
├── main.py                      # Main entry point
├── train.py                     # Training script
├── evaluate.py                  # Evaluation script
├── inference.py                 # Inference script
├── diagnose.py                  # Data diagnostic tool
│
├── config/                      # Configuration
│   ├── __init__.py
│   └── config.py               # Centralized config (Config dataclass)
│
├── models/                      # Model modules
│   ├── __init__.py
│   ├── center_net.py           # CenterDetectionNet main model
│   ├── backbone.py             # ResNet18/34 encoder
│   └── head.py                 # HeatmapHead decoder
│
├── data/                        # Data modules
│   ├── __init__.py
│   ├── preprocessing.py        # NIfTI loading, slice extraction, coord transform
│   ├── dataset.py              # SpineCenterDataset
│   └── transforms.py           # Data augmentation
│
├── utils/                       # Utilities
│   ├── __init__.py
│   ├── device.py               # Cross-platform device management (MPS/CUDA/CPU)
│   ├── heatmap.py              # Heatmap generation & decoding
│   ├── losses.py               # Loss functions (AWing/Focal/WeightedMSE)
│   ├── metrics.py              # Evaluation metrics (MRE/SDR)
│   └── visualization.py        # Visualization tools
│
├── tests/                       # Tests (TDD)
│   ├── test_preprocessing.py
│   ├── test_dataset.py
│   ├── test_heatmap.py
│   ├── test_model.py
│   └── test_metrics.py
│
└── Model/                       # Training output
    ├── best_model.pth          # Best model weights (~271 MB)
    ├── final_model.pth         # Final model weights (~271 MB)
    └── training_history.json   # Training history
```

---

## Quick Start

### Training

```bash
# Train with default configuration
python train.py

# Custom training parameters
python train.py --epochs 100 --batch-size 16 --lr 5e-5

# Use a different backbone
python train.py --backbone resnet18

# Without pretrained weights
python train.py --no-pretrained
```

### Evaluation

```bash
python evaluate.py --checkpoint Model/best_model.pth
```

### Inference

```bash
# Basic inference
python inference.py path/to/image.nii.gz

# Full options
python inference.py path/to/image.nii.gz \
    --checkpoint Model/best_model.pth \
    --output result.png \
    --show-heatmaps
```

### Data Diagnostics

```bash
python diagnose.py
```

---

## Model Architecture

### Encoder-Decoder Architecture

```
Input: (B, 1, 320, 320) grayscale MRI
         |
+------------------------------------+
|         ResNet34 Backbone          |
|------------------------------------|
| conv1 (7x7, stride=2)  -> 160x160 |
| layer1 (64 ch)         -> 80x80   |
| layer2 (128 ch)        -> 40x40   |
| layer3 (256 ch)        -> 20x20   |
| layer4 (512 ch)        -> 10x10   |
+------------------------------------+
         |
+------------------------------------+
|          HeatmapHead               |
|------------------------------------|
| up1: 512->256 ch @ 20x20          |
| up2: 256->128 ch @ 40x40          |
| up3: 128->64 ch  @ 80x80          |
| up4: 64->64 ch   @ 160x160        |
| final_conv: 64->5 ch              |
| sigmoid activation                |
+------------------------------------+
         |
Output: (B, 5, 160, 160) Heatmaps
         |
    Weighted Average Decoding
         |
Output: (B, 5, 2) Coordinates [L1-L5 (x, y)]
```

### Key Design Choices

| Component | Implementation | Description |
|-----------|---------------|-------------|
| **Backbone** | ResNet34 (ImageNet pretrained) | Strong feature extraction |
| **Single-channel Adaptation** | Averaged conv1 weights | Leverages pretrained weights for grayscale MRI |
| **Upsampling** | Bilinear interpolation + Conv | Progressive spatial resolution recovery |
| **Output Activation** | Sigmoid | Constrains output to [0, 1] |
| **Coordinate Decoding** | Weighted Average | Sub-pixel accuracy, superior to argmax |

---

## Training Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| Batch Size | 8 | |
| Learning Rate | 1e-4 | Initial LR |
| Weight Decay | 1e-4 | L2 regularization |
| Max Epochs | 500 | |
| Early Stopping | 15 | Patience |
| Optimizer | AdamW | |
| Scheduler | CosineAnnealingLR | |
| Loss Function | AdaptiveWingLoss | More sensitive to small errors |

### Data Split

| Set | Ratio |
|-----|-------|
| Train | 80% |
| Validation | 10% |
| Test | 10% |

### Available Loss Functions

| Loss | Purpose |
|------|---------|
| `awing` (default) | Adaptive Wing Loss - sensitive to small errors |
| `focal` | Focal Loss - addresses class imbalance |
| `weighted_mse` | Weighted MSE - peak region weight 10.0, background 1.0 |
| `mse` | Standard MSE |
| `combined` | MSE + L1 + peak distance |

---

## Evaluation Metrics

**MRE (Mean Radial Error)**: Average Euclidean distance between predicted and ground truth coordinates (in pixels).

**SDR (Successful Detection Rate)**: Percentage of detections within a given distance threshold.

```
=== Test Results ===
MRE: 1.37 +/- 1.05 pixels
SDR@2.0: 78.2%
SDR@4.0: 97.6%
SDR@10.0: 100.0%
```

---

## Python API

```python
from inference import load_model, predict_single_image

# Load model
model, config, device = load_model("Model/best_model.pth")

# Predict
results = predict_single_image(model, "path/to/image.nii.gz", config, device)

# Results format:
# {
#     "original_size": (320, 320),
#     "landmarks": {"L1": (x1, y1), "L2": (x2, y2), ...}
# }
```

---

## Testing

This project follows TDD (Test-Driven Development) principles.

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_model.py -v

# Run a single test
python -m pytest tests/test_preprocessing.py::TestMRIPreprocessor::test_load_labels_format -v

# With coverage
python -m pytest tests/ -v --cov=.
```

---

## Cross-Platform Support

| Platform | Device | Status |
|----------|--------|--------|
| macOS | MPS (Apple Silicon) | Supported |
| Linux | CUDA (NVIDIA GPU) | Supported |
| Windows | CUDA (NVIDIA GPU) | Supported |
| Any | CPU | Supported |

---

## License

This project is for research and educational purposes only.
