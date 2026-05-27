"""extract latent distribution statistics from training set (normal samples only)"""
import torch
import numpy as np
from torch.utils.data import DataLoader
from mmengine.config import Config
from mmengine.registry import MODELS
from tqdm import tqdm

import model
from dataset.road_dataset import RoadAnomalyDataset


def main():
    cfg = Config.fromfile('config/train_ms_vae.py')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[*] device: {device}')

    model = MODELS.build(cfg.model).to(device)
    ckpt = torch.load('checkpoints/best.pth', map_location=device)
    model.load_state_dict(ckpt)
    model.eval()
    print('[*] model loaded')

    train_dataset = RoadAnomalyDataset(**cfg.train_data)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False, num_workers=4)
    print(f'[*] train samples: {len(train_dataset)}')

    mu_list = []
    with torch.no_grad():
        for x, _ in tqdm(train_loader, desc='extracting latents'):
            x = x.to(device)
            z, _, _ = model.encoder(x)
            mu = z[:, :z.shape[1] // 2]  # z = [mu|logvar], (B, 64, 32, 32)
            mu = mu.mean(dim=[2, 3])     # global avg pool → (B, 64)
            mu_list.append(mu.cpu().numpy())

    all_mu = np.concatenate(mu_list, axis=0)  # (N, z_dim)
    mean = all_mu.mean(axis=0)
    cov = np.cov(all_mu, rowvar=False)

    # regularize covariance for inversion stability
    cov += np.eye(cov.shape[0]) * 1e-4

    torch.save({
        'mean': torch.from_numpy(mean).float(),
        'cov': torch.from_numpy(cov).float(),
        'n_samples': len(all_mu),
    }, 'checkpoints/latent_stats.pth')
    print(f'[*] saved latent_stats.pth ({len(all_mu)} samples, z_dim={mean.shape[0]})')


if __name__ == '__main__':
    main()
