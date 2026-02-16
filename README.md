# Dino-SAE: VAE Training with DINOv3 Teacher

This project implements a Variational Autoencoder (VAE) training pipeline where a student model (custom CNN encoder + DINOv3 backbone) learns to reconstruct images while matching the feature space of a frozen **DINOv3 Teacher**.

## 📦 Installation

1.  **Clone the repository**:
    ```bash
    git clone <repo_url>
    cd dino-sae
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: Ensure you have a CUDA-enabled PyTorch installation.*

## 📂 Data Preparation

The training supports two datasets: **MIT** and **ImageNet**.

### 1. MIT Dataset
The loader expects a root directory where each subdirectory represents a scene containing images (e.g., `dir_0_mip2.jpg`).
*   **Default Path**: `/workspace/mit_dataset`
*   **Structure**:
    ```
    mit_dataset/
    ├── scene_001/
    │   ├── dir_0_mip2.jpg
    │   ├── dir_1_mip2.jpg
    │   └── ...
    ├── scene_002/
    └── ...
    ```

### 2. ImageNet (Mini)
Standard ImageNet structure.
*   **Default Path**: `/workspace/imagenet-mini`

## 🧠 Model Checkpoints

You need the pre-trained DINOv3 (ViT-B/16) teacher checkpoint.
*   **Default File**: `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`
*   Place this file in the root directory or specify its path via `--teacher-checkpoints`.

## 🚀 Training

To train the model, use `train.py`.

### Basic Usage
Train on MIT dataset:
```bash
python train.py --datasets mit --batch-size 32 --epochs 12
```

Train on ImageNet:
```bash
python train.py --datasets imagenet --batch-size 32
```

Train on Both (Sequential):
```bash
python train.py --datasets mit imagenet
```

### Key Arguments
| Argument | Default | Description |
| :--- | :--- | :--- |
| `--datasets` | `['mit', 'imagenet']` | List of datasets to use. |
| `--batch-size` | `32` | Batch size per step. |
| `--lr` | `1e-4` | Learning rate. |
| `--mit-path` | `/workspace/mit_dataset` | Path to MIT dataset root. |
| `--imagenet-path` | `/workspace/imagenet-mini` | Path to ImageNet dataset root. |
| `--teacher-checkpoints` | `dinov3...pth` | Path to teacher weights. |
| `--output-dir` | `output` | Directory for logs and visualizations. |

## 📊 Visualization & Output

Training artifacts are saved in `--output-dir` (default: `output/`).
*   **`loss_curve.png`**: Plots the total loss, Cosine loss, MSE, and SSIM over time. (Updates in-place).
*   **`recon_vis_step_X.png`**: Visual comparison of **Ground Truth vs. Reconstruction**.
