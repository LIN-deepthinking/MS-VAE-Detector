import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from mmengine.config import Config
from mmengine.registry import MODELS
from tqdm import tqdm
import os

import model
from dataset.road_dataset import RoadAnomalyDataset
from loss import ReconLoss,KLLoss,MultiLoss

def main():
    cfg = Config.fromfile('config/train_ms_vae.py')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[*] device : {device}')

    model = MODELS.build(cfg.model).to(device)
    print(f'[*] model bulit ,params : {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

    train_dataset = RoadAnomalyDataset(**cfg.train_data)
    val_dataset = RoadAnomalyDataset(**cfg.val_data)

    train_loader = DataLoader(train_dataset,batch_size=cfg.batch_size,shuffle=True,num_workers=4,pin_memory=True)
    val_loader = DataLoader(val_dataset,batch_size=cfg.batch_size,shuffle=False,num_workers=2,pin_memory=True)
    print(f'[*] train:{len(train_dataset)} val:{len(val_dataset)}')

    loss_fn = MultiLoss({
        'recon': ReconLoss(weight=1.0),
        'kl': KLLoss(weight=cfg.kl_weight),
    })

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,weight_decay=1e-5)
    os.makedirs('checkpoints', exist_ok=True)
    best_val_loss = float('inf')

    for epoch in range(cfg.epochs):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader,desc = f'[{epoch+1}/{cfg.epochs}] train')
        for x,_ in pbar:
            x = x.to(device)
            output_dict = model(x)
            total,items= loss_fn(output_dict,x)
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
            train_loss += total.item()
            pbar.set_postfix({'loss': f'{total.item():.4f}', 'recon': f'{items["recon"].item():.4f}',
                              'kl': f'{items["kl"].item():.6f}'})
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x,_ in val_loader:
                x = x.to(device)
                output_dict = model(x)
                total,_ = loss_fn(output_dict,x)
                val_loss += total.item()
        val_loss /= len(val_loader)

        print(f'[*] Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}')

        torch.save(model.state_dict(), f'checkpoints/epoch_{epoch+1:03d}.pth')
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'checkpoints/best.pth')
            print(f'[*] best model saved, val_loss={best_val_loss:.4f}')


if __name__ == '__main__':
    main()