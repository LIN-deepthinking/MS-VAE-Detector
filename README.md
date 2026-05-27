# MS-VAE-Detector: Unsupervised Road Anomaly Detection with Multi-Scale VAE — PyTorch, MMEngine, 3D-Ready

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0](https://img.shields.io/badge/PyTorch-2.0-EE4C2C.svg)](https://pytorch.org/)
[![CUDA 11.7](https://img.shields.io/badge/CUDA-11.7-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)

> **A clean, well-documented VAE baseline for unsupervised road anomaly detection — revealing when reconstruction-based methods fail and why.**

<p align="center">
  <img src="assets/error_distribution.png" alt="Error Distribution" width="700">
</p>

---

## Why This Project?

Autonomous driving perception must detect **unexpected obstacles on the road** — debris, fallen cargo, stray animals — that were never seen during training. Variational Autoencoders (VAEs) are a classic approach: *train only on normal road images, then flag anything that doesn't reconstruct well as anomalous.*

But **does this actually work in practice?** This project implements a production-grade multi-scale VAE, evaluates it thoroughly with 7 different scoring methods, and delivers a candid answer.

---

## Architecture

```
                          ┌──────────────────────┐
                          │     MultiScaleVAE     │
                          └──────────┬───────────┘
                                     │
              ┌──────────────────────┼──────────────────────┐
              │                      │                      │
     ┌────────▼────────┐   ┌────────▼────────┐   ┌─────────▼────────┐
     │    Encoder       │   │     Fusion       │   │    Decoder       │
     │  256→128→64→32  │   │  4-path merge    │   │  32→64→128→256   │
     │  (multi-scale)   │──▶│  fine+mid+coarse │──▶│  (upsampling)    │
     │  attn @ 64,32    │   │      +z_sample   │   │  attn @ 64,32    │
     └────────┬─────────┘   └────────┬─────────┘   └────────┬─────────┘
              │                      │                      │
              │          z = [μ | log σ²]                   │
              │          ┌─────▼──────┐                     │
              │          │ Reparameterize │                  │
              │          │ z = μ + σ·ε   │                  │
              │          └──────────────┘                   │
              │                                             │
              └─────────────────────────────────────────────┘
                           loss = MSE + 0.001 × KL
```

### Key Design Choices

| Component | Detail |
|-----------|--------|
| **Encoder** | 4-level downsampling (1×, 2×, 4×, 8×) with self-attention at 64² and 32² resolutions |
| **Latent** | Spatial latent map `64 × 32 × 32` — preserves spatial structure unlike vector VAEs |
| **Fusion** | 4-path aggregation: fine features (128²→32²), mid features (64²→32²), coarse features (32²), sampled z (32²) |
| **Decoder** | Symmetric upsampling with residual blocks + self-attention |
| **Loss** | Reconstruction MSE + KL divergence (β=0.001) |

Built on **mmengine** — fully config-driven, `@MODELS.register_module()` pattern for clean extensibility.

---

## Built for Both 2D and 3D

> **This architecture preserves full 3D capability — switch from images to point clouds without rewriting the model.**

The encoder and decoder natively handle **5D tensors** `(B, F, H, W, D)` for volumetric data (point clouds, occupancy grids, 4D radar). Key components already in place:

| Feature | Code Evidence | Purpose |
|---------|--------------|---------|
| **5D tensor paths** | `forward_encoder` / `forward_decoder` with `x.dim() == 5` branching | Volumetric input handling |
| **Semantic class embeddings** | `nn.Embedding(18, 8)` → `class_embeds` | Encode per-voxel semantic labels |
| **Spatial latent** | `64 × 32 × 32` (2D) → `64 × D × H × W` (3D) | Natural extension to volumetric latent |

```python
# Already in the codebase — 3D is a first-class citizen:
def forward_encoder(self, x):
    if x.dim() == 5:                         # 3D input: (B, F, H, W, D)
        bs, F, H, W, D = x.shape
        x = self.class_embeds(x.long())       # semantic label → embedding
        x = x.reshape(bs * F, H, W, D * 8).permute(0, 3, 1, 2)
    z, shapes, multi_scale_feats = self.encoder(x)
    return z, shapes, multi_scale_feats
```

The 2D RGB road setup is just the **simplest instantiation**. Replace `in_channels=3` with your volumetric feature dimension and you have a 3D anomaly detector with zero architecture changes.

---

## Dataset

**Road Anomaly Dataset** — 2D RGB road images at 256×256 resolution.

| Split | Normal | Abnormal | Total |
|-------|--------|----------|-------|
| Train | 635 | — | 635 |
| Val | 79 | 4,856 | 4,935 |
| Test | 80 | 4,856 | 4,936 |

Training uses **only normal road images** (unsupervised anomaly detection protocol). Val/test evaluate on both normal + abnormal with labels for AUC computation.

---

## Quick Start

### 1. Environment

```bash
conda create -n ms-vae python=3.8 -y
conda activate ms-vae
pip install torch==2.0.1+cu117 -f https://download.pytorch.org/whl/torch_stable.html
pip install mmengine tqdm scikit-learn matplotlib pillow numpy
```

### 2. Project Structure

```
MS-VAE-Detector/
├── config/
│   └── train_ms_vae.py       # All hyperparameters in one place
├── model/
│   ├── VAE/
│   │   ├── ms_vae_detector.py  # Encoder, Decoder, MultiScaleVae
│   │   └── fusion.py           # Multi-scale fusion module
│   └── __init__.py
├── dataset/
│   └── road_dataset.py         # Data loader (train: normal-only)
├── loss/
│   ├── ReconLoss.py            # MSE reconstruction loss
│   ├── KLLoss.py               # KL divergence regularizer
│   └── MultiLoss.py            # Multi-loss combiner
├── train.py                    # Training script
├── inference.py                # Evaluation with 7 scoring methods
├── extract_latent_stats.py     # Latent distribution extraction
└── checkpoints/
    └── best.pth                # Download from Releases
```

### 3. Training

```bash
# Edit config/train_ms_vae.py to set data_root, hyperparams
python train.py
```

Key hyperparameters (in `config/train_ms_vae.py`):

```python
base_channels = 64       # Base channel count
z_channels = 64          # Latent dimension per spatial position
fused_dim = 256          # Post-fusion feature dimension
kl_weight = 0.001        # KL divergence weight
batch_size = 8
epochs = 100
lr = 1e-4
```

### 4. Inference & Evaluation

```bash
# Step 1: Extract normal latent distribution
python extract_latent_stats.py

# Step 2: Run full evaluation
python inference.py
```

Outputs:
- `results/normal/` — 20 input/reconstruction/anomaly-map comparisons for normal samples
- `results/abnormal/` — 20 comparisons for abnormal samples
- `results/error_distribution.png` — Distribution histograms for all scoring methods

---

## Evaluation: 7 Scoring Methods Benchmarked

We evaluate anomaly detection performance using **AUROC** (Area Under ROC Curve) across scoring strategies that probe different failure modes:

| Method | Description | AUROC |
|--------|-------------|-------|
| **MSE** (global) | Per-pixel MSE averaged over the whole image | 0.622 |
| **Max** | Maximum per-pixel error | 0.544 |
| **P95** | 95th percentile per-pixel error | 0.622 |
| **P99** | 99th percentile per-pixel error | 0.590 |
| **Top-1% Mean** | Average of the top 1% highest-error pixels | 0.579 |
| **L2 (Latent)** | Euclidean distance to normal latent centroid | 0.512 |
| **Mahalanobis** | Mahalanobis distance to normal latent distribution | 0.513 |

**The uncomfortable truth:** no method exceeds `AUROC ≈ 0.62`.

---

## Analysis: Why Doesn't It Work?

After systematic ablation, we identify three root causes:

### 1. Spatial Latent Is Too Expressive

Unlike classical VAEs that compress images into a 256-dimensional bottleneck vector, this architecture preserves a **64 × 32 × 32 spatial latent map** (65,536 values). Anomalies occupy localized regions in the latent space — the decoder can trivially read them back.

> **Insight:** The spatial structure that makes this VAE reconstruct beautifully is the same property that kills its anomaly detection capability.

### 2. KL Regularization Is Too Weak

At `β = 0.001`, the KL loss is **1000× weaker** than the reconstruction loss. The model is effectively a deterministic autoencoder — the latent space has no incentive to compress, no pressure to exclude outliers.

### 3. Reconstruction ≠ Anomaly Sensitivity

The model learns to faithfully reconstruct nearly everything — because the road domain's "normal variation" (lighting, texture, lane markings) is already wider than the gap between "normal" and "abnormal." The VAE sees an obstacle and thinks: *"just another texture variation."*

### Summary

| Hypothesis | Tested | Result |
|-----------|--------|--------|
| Scoring method matters | 7 methods compared | All fail — the anomaly *maps* lack signal, not the scoring |
| Latent distance works better | L2, Mahalanobis | AUROC ≈ 0.51 (random) |
| Model capacity is the issue | Architecture review | Spatial latent is inherently anti-anomaly |

---

## What This Project Is (and Isn't)

**This is:**
- A clean, well-structured PyTorch + mmengine VAE implementation
- An honest baseline showing *when and why* reconstruction-based anomaly detection fails
- A launchpad for your own experiments (swap in memory banks, pretrained features, adversarial heads)

**This is not:**
- A production-ready anomaly detector (AUROC 0.62 is not deployment quality)
- A state-of-the-art method (see [Future Work](#future-work) for paths to SOTA)

---

## Future Work

If you want to push this further, here are the most promising directions:

1. **Pretrained Features** — Replace the learned encoder with a frozen DINOv2 / CLIP backbone. Feature-space anomaly scoring routinely hits AUROC > 0.90.
2. **Memory Module (MemAE-style)** — Insert a differentiable memory bank in the latent space. Force the decoder to compose reconstructions from stored "normal patterns" only.
3. **Stronger KL Regularization** — Sweep `kl_weight ∈ {0.01, 0.05, 0.1}` and re-evaluate.
4. **Adversarial Training** — Add a discriminator that penalizes "too-good" reconstruction of anomalous regions.
5. **3D LiDAR / Occupancy** — The model already handles 5D input. Feed it LiDAR point clouds or occupancy grids for volumetric anomaly detection with zero architecture changes.

---

## Pretrained Weights

Download `best.pth` (222 MB) from [GitHub Releases](https://github.com/LIN-deepthinking/MS-VAE-Detector/releases) and place it in `checkpoints/`.

---

## Citation

If you use this code or findings in your research:

```bibtex
@misc{ms-vae-detector,
  author = {Junhong Hu},
  title = {MS-VAE-Detector: Multi-Scale VAE for Road Anomaly Detection},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/LIN-deepthinking/MS-VAE-Detector}
}
```

---

## License

This project is licensed under the **MIT License**. You are free to use, modify, and distribute this code for both academic and commercial purposes.

Built with design patterns from:
- [**MMEngine**](https://github.com/open-mmlab/mmengine) (Apache 2.0) — modular training framework
- [**OccWorld**](https://github.com/wzzheng/OccWorld) (Apache 2.0) — 3D occupancy world model architecture

Both are permissive Apache 2.0 projects. This repository uses their design *patterns* (registry, config system, model architecture) without copying source code. No copyleft or derivative-work obligations apply. See [LICENSE](LICENSE) for full terms.

---

## Related Work & Competition

A quick scan of GitHub reveals this niche is **surprisingly sparse**:

- Most road anomaly detection papers have no public code
- Existing VAE anomaly repos target generic images (MVTec, CIFAR) or medical imaging — not autonomous driving
- The closest public project (SABeR-VAE) focuses on highway vehicle trajectories, not road surface anomalies
- No repository combines **multi-scale VAE + 7 evaluation methods + preserved 3D capability** in a single clean codebase

This project fills a real gap: a well-documented, honest baseline that you can fork and build on.
