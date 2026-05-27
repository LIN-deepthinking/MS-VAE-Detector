import torch.nn as nn

class MultiLoss(nn.Module):

    def __init__(self,loss_dict):
        super().__init__()
        self.losses = nn.ModuleDict(loss_dict)

    def forward(self,output_dict,labels):
        total_loss = 0.0
        loss_items = {}
        for name,loss_fn in self.losses.items():
            val = loss_fn(output_dict,labels)
            loss_items[name] = val
            total_loss += val
        loss_items["total_loss"] = total_loss
        return total_loss, loss_items