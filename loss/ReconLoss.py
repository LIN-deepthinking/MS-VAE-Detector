import torch.nn as nn
import torch.nn.functional as F


class ReconLoss(nn.Module):

    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = weight

    def forward(self, output_dict, labels):
        return self.weight * F.mse_loss(output_dict['logits'], labels)
