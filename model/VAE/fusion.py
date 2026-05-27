import torch.nn as nn
from mmengine.registry import MODELS
from mmengine.model import BaseModule

@MODELS.register_module()
class Fusion(BaseModule):
    def __init__(self,ms_channels,latent_dim,fused_dim,init_cfg=None):
        super().__init__(init_cfg)
        self.ms_channels = ms_channels
        self.latent_dim = latent_dim
        self.fused_dim = fused_dim

        self.down_fine = nn.Conv2d(ms_channels[0],
                                   fused_dim,
                                   kernel_size=4,
                                   stride=4)
        self.down_mid = nn.Conv2d(ms_channels[1],
                                  fused_dim,
                                  kernel_size=2,
                                  stride=2)
        self.proj_coarse = nn.Conv2d(ms_channels[2],
                              fused_dim,
                              kernel_size=1,)
        self.proj_z_sampled = nn.Conv2d(latent_dim,
                                fused_dim,
                                1)
        self.fuse_conv = nn.Conv2d(fused_dim,
                                   fused_dim,
                                   3,1,1)


    def forward(self,multi_scale_feats,z):
        f_fine = self.down_fine(multi_scale_feats[0])
        f_mid = self.down_mid(multi_scale_feats[1])
        f_coarse = self.proj_coarse(multi_scale_feats[2])
        f_z =self.proj_z_sampled(z)

        fused = f_fine + f_mid + f_coarse + f_z

        return self.fuse_conv(fused)




