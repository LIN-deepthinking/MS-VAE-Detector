import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from mmengine.config import Config
from mmengine.registry import MODELS
from tqdm import tqdm
import os
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

import model
from dataset.road_dataset import RoadAnomalyDataset


def compute_anomaly_map(logits, input_img):
    """per-pixel MSE between reconstruction and original"""
    diff = (logits - input_img) ** 2
    anomaly_map = diff.mean(dim=1)  # (B, H, W)
    return anomaly_map


def anomaly_score(anomaly_map, method='max'):
    """compute a scalar anomaly score from per-pixel error map"""
    flat = anomaly_map.flatten()
    if method == 'max':
        return flat.max().item()
    elif method == 'p95':
        return flat.quantile(0.95).item()
    elif method == 'p99':
        return flat.quantile(0.99).item()
    elif method == 'mean':
        return flat.mean().item()
    elif method == 'top1_mean':
        k = max(1, len(flat) // 100)
        return flat.topk(k).values.mean().item()
    else:
        raise ValueError(f'unknown method: {method}')


def save_comparison(input_img, recon, anomaly_map, save_path, label_str, mse_val):
    """save input / reconstruction / anomaly heatmap side by side"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # input
    img_np = input_img.permute(1, 2, 0).cpu().numpy()
    img_np = np.clip(img_np, 0, 1)
    axes[0].imshow(img_np)
    axes[0].set_title('Input')
    axes[0].axis('off')

    # reconstruction
    recon_np = recon.permute(1, 2, 0).cpu().numpy()
    recon_np = np.clip(recon_np, 0, 1)
    axes[1].imshow(recon_np)
    axes[1].set_title('Reconstruction')
    axes[1].axis('off')

    # anomaly heatmap
    heatmap = anomaly_map.cpu().numpy()
    im = axes[2].imshow(heatmap, cmap='jet')
    axes[2].set_title(f'Anomaly Map ({label_str}, mse={mse_val:.6f})')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    cfg = Config.fromfile('config/train_ms_vae.py')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[*] device: {device}')

    # model
    model = MODELS.build(cfg.model).to(device)
    ckpt = torch.load('checkpoints/best.pth', map_location=device)
    model.load_state_dict(ckpt)
    model.eval()
    print('[*] model loaded')

    # dataset
    test_data = dict(root=cfg.data_root, split='test', image_size=cfg.image_size)
    test_dataset = RoadAnomalyDataset(**test_data)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)
    print(f'[*] test samples: {len(test_dataset)}')

    os.makedirs('results/normal', exist_ok=True)
    os.makedirs('results/abnormal', exist_ok=True)

    # load latent statistics for distance-based scoring
    latent_stats = torch.load('checkpoints/latent_stats.pth', map_location='cpu')
    latent_mean = latent_stats['mean'].to(device)
    inv_cov = torch.linalg.inv(latent_stats['cov']).to(device)
    print(f'[*] latent stats loaded ({latent_stats["n_samples"]} train samples)')

    scores = {m: {'normal': [], 'abnormal': []}
              for m in ['mse', 'max', 'p95', 'p99', 'top1_mean', 'l2', 'mahal']}

    with torch.no_grad():
        for idx, (x, label) in enumerate(tqdm(test_loader, desc='inference')):
            x = x.to(device)
            out = model(x)
            logits = out['logits']
            z_mu = out['z_mu']  # (B, z_dim)

            anomaly_map = compute_anomaly_map(logits, x)

            mse = F.mse_loss(logits, x).item()
            label_str = 'normal' if label.item() == 0 else 'abnormal'
            n_bucket = 'normal' if label.item() == 0 else 'abnormal'

            scores['mse'][n_bucket].append(mse)

            for method in ['max', 'p95', 'p99', 'top1_mean']:
                s = anomaly_score(anomaly_map[0], method=method)
                scores[method][n_bucket].append(s)

            # latent distances (pool spatial dims first: B,64,32,32 → B,64)
            z_vec = z_mu.mean(dim=[2, 3])
            diff = z_vec - latent_mean  # (1, 64)
            l2_dist = torch.norm(diff, dim=1).item()
            scores['l2'][n_bucket].append(l2_dist)

            d = diff.unsqueeze(1)  # (1, 1, 64)
            mahal = torch.sqrt(torch.bmm(torch.bmm(d, inv_cov.unsqueeze(0)), d.transpose(1, 2))).item()
            scores['mahal'][n_bucket].append(mahal)

            cnt = len(scores['mse']['normal']) if label.item() == 0 else len(scores['mse']['abnormal'])
            if cnt <= 20:
                save_path = f'results/{label_str}/{label_str}_{idx:04d}.png'
                save_comparison(x[0], logits[0], anomaly_map[0], save_path, label_str, mse)

    # AUROC for each method
    n_methods = len(scores)
    for method in ['mse', 'max', 'p95', 'p99', 'top1_mean', 'l2', 'mahal']:
        all_s = np.array(scores[method]['normal'] + scores[method]['abnormal'])
        all_l = np.array([0] * len(scores[method]['normal']) + [1] * len(scores[method]['abnormal']))
        auroc = roc_auc_score(all_l, all_s)
        n_avg = np.mean(scores[method]['normal'])
        a_avg = np.mean(scores[method]['abnormal'])
        ratio = a_avg / (n_avg + 1e-12)
        print(f'[*] {method:>10s} | Normal: {n_avg:.6f} | Abnormal: {a_avg:.6f} | ratio: {ratio:.2f}x | AUROC: {auroc:.4f}')

    # distribution plot with all methods
    n_cols = 3
    n_rows = (n_methods + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6 * n_rows))
    for ax, (method, data) in zip(axes.flatten(), scores.items()):
        all_s = np.array(data['normal'] + data['abnormal'])
        all_l = np.array([0] * len(data['normal']) + [1] * len(data['abnormal']))
        auc = roc_auc_score(all_l, all_s)
        ax.hist(data['normal'], bins=50, alpha=0.6, label='normal', color='green')
        ax.hist(data['abnormal'], bins=50, alpha=0.6, label='abnormal', color='red')
        ax.set_title(f'{method} (AUROC={auc:.4f})')
        ax.legend()
    # hide unused subplots
    for i in range(n_methods, len(axes.flatten())):
        axes.flatten()[i].set_visible(False)
    plt.tight_layout()
    plt.savefig('results/error_distribution.png', dpi=150)
    plt.close()
    print('[*] saved results/error_distribution.png')


if __name__ == '__main__':
    main()

