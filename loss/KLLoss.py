import torch
import torch.nn as nn


class KLLoss(nn.Module):

    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = weight

    def forward(self, output_dict, labels):
        mu = output_dict['z_mu']
        sigma = output_dict['z_sigma']
        kl = -0.5 * torch.mean(1 + 2 * torch.log(sigma + 1e-8) - mu ** 2 - sigma ** 2)
        return self.weight * kl
