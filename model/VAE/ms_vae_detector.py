import torch.nn as nn
import torch
import numpy as np
from copy import deepcopy
import torch.nn.functional as F
from mmengine.registry import MODELS
from mmengine.model import BaseModule

def nonlinear(x):
    return x*torch.sigmoid(x)

def normalize(in_channels):
    if in_channels <=32:
        num_groups = in_channels//4
    else:
        num_groups = 32
    return nn.GroupNorm(num_groups = num_groups,num_channels = in_channels,eps = 1e-6,affine = True)

class upSample(nn.Module):
    def __init__(self,in_channels,with_conv):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv2d(in_channels,in_channels,kernel_size = 3,stride = 1,padding = 1,bias = False)

    def forward(self, x,shape):
        x = F.interpolate(x, scale_factor = 2, mode = 'nearest')
        diffY = shape[0]-x.size()[2]
        diffX = shape[1]-x.size()[3]
        x = torch.nn.functional.pad(x, [diffX//2,diffX-diffX//2,diffY//2,diffY-diffY//2])
        if self.with_conv:
            x = self.conv(x)
        return x

class DownSample(nn.Module):
    def __init__(self,in_channels,with_conv):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv2d(in_channels,in_channels,kernel_size = 3,stride = 2,padding = 1,bias = False)

    def forward(self, x):
        if self.with_conv:
            x = self.conv(x)
        else:
            x = torch.nn.functional.avg_pool2d(x,kernel_size = 2,stride = 2)
        return x

class ResnetBlock(nn.Module):
    def __init__(self,*,in_channels,out_channels=None,conv_shortcut = False,dropout):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.use_conv_shortcut = conv_shortcut
        #self.dropout = dropout

        self.norm1 = normalize(in_channels)
        self.Conv1 = nn.Conv2d(in_channels,
                               out_channels,
                               kernel_size = 3,
                               stride = 1,
                               padding = 1,)

        self.norm2 = normalize(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.Conv2 = nn.Conv2d(out_channels,
                               out_channels,
                               kernel_size = 3,
                               stride = 1,
                               padding = 1,)

        if in_channels != out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = nn.Conv2d(in_channels,
                                               out_channels,
                                               kernel_size = 3,
                                               stride = 1,
                                               padding = 1,)
            else:
                self.nin_conv_shortcut = nn.Conv2d(in_channels,
                                                   out_channels,
                                                   kernel_size = 1,
                                                   stride=1,
                                                   padding = 0,)

    def forward(self, x):
        h = x
        h = self.norm1(h)
        h = nonlinear(h)
        h = self.Conv1(h)

        h = self.norm2(h)
        h = nonlinear(h)
        h = self.dropout(h)
        h = self.Conv2(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_conv_shortcut(x)

        return x+h

class Attention(nn.Module):
    def __init__(self,in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm_ = normalize(in_channels)
        self.query = nn.Conv2d(in_channels,
                               in_channels,
                               kernel_size = 1,
                               stride = 1,
                               padding = 0,)

        self.key = nn.Conv2d(in_channels,
                             in_channels,
                             kernel_size =1,
                             stride = 1,
                             padding = 0,)
        self.value = nn.Conv2d(in_channels,
                               in_channels,
                               kernel_size =1,
                               stride = 1,
                               padding = 0,)
        self.proj = nn.Conv2d(in_channels,
                              in_channels,
                              kernel_size = 1,
                              stride = 1,
                              padding = 0,)

    def forward(self,x):

        h_ = x
        h_ = self.norm_(h_)

        q = self.query(h_)
        k = self.key(h_)
        v = self.value(h_)

        bs,chan,h,w = q.shape
        bs, chan, h, w = int(bs), int(chan), int(h), int(w)
        q = q.reshape(bs,chan,h*w).permute(0,2,1)
        k = k.reshape(bs,chan,h*w)
        attn_w = torch.bmm(q,k)
        attn_w = attn_w * (chan**(-0.5))
        attn_w = torch.nn.functional.softmax(attn_w,dim = 2)

        v = v.reshape(bs,chan,h*w)
        attn_w = attn_w.permute(0,2,1)
        h_ = torch.bmm(v,attn_w)
        h_ = h_.reshape(bs,chan,h,w)

        h_ = self.proj(h_)

        return x + h_

@MODELS.register_module()
class Encoder(BaseModule):
    def __init__(self,*,ch,ch_mult=(1,2,4,8),num_res_block,att_resolutions,dropout=0.0,
                 resample_with_conv = True,in_channels,resolution,z_channels,double_z=True,init_cfg=None):
        super().__init__(init_cfg)

        self.ch = ch
        self.num_res_block = num_res_block
        self.num_resolutions = len(ch_mult)
        self.resolution = resolution
        self.in_channels = in_channels


        self.conv_in = torch.nn.Conv2d(in_channels,
                                       self.ch,
                                       kernel_size = 3,
                                       stride = 1,
                                       padding = 1,)
        curr_resolution = resolution
        in_ch_mult = (1,)+tuple(ch_mult)
        self.down_model = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            res_block = nn.ModuleList()
            att_block = nn.ModuleList()
            block_in_channels = ch*in_ch_mult[i_level]
            block_out_channels = ch*ch_mult[i_level]
            for i_block in range(self.num_res_block):
                res_block.append(ResnetBlock(in_channels = block_in_channels,
                                             out_channels = block_out_channels,
                                             dropout=dropout,
                                         ))
                block_in_channels = block_out_channels
                if curr_resolution in att_resolutions:
                    print('[*] Encoder has Attn at i_level, i_block: %d, %d' % (i_level, i_block))
                    att_block.append(Attention(block_in_channels))
            down = nn.Module()
            down.Res = res_block
            down.Attn = att_block
            #the last level does not downsample
            if i_level != self.num_resolutions-1:
                down.DownSample = DownSample(block_in_channels,resample_with_conv)
                curr_resolution = curr_resolution//2
            self.down_model.append(down)

        #mid

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in_channels,
                                           out_channels=block_in_channels,
                                           dropout=dropout)
        self.mid.attn_1 = Attention(block_in_channels)
        self.mid.block_2 = ResnetBlock(in_channels=block_in_channels,
                                           out_channels=block_in_channels,
                                           dropout=dropout)

        #last
        self.norm_out = normalize(block_in_channels)
        self.conv_out = torch.nn.Conv2d(block_in_channels,
                                        2 * z_channels if double_z else z_channels,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x):
        shapes = []
        multi_scale_feats = []
        h = self.conv_in(x)

        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_block):
                h = self.down_model[i_level].Res[i_block](h)
                if len(self.down_model[i_level].Attn) > 0:
                    h = self.down_model[i_level].Attn[i_block](h)

            if i_level != self.num_resolutions - 1:
                if i_level == 1:
                    multi_scale_feats.append(h)
                elif i_level == 2:
                    multi_scale_feats.append(h)

                shapes.append(h.shape[-2:])
                h = self.down_model[i_level].DownSample(h)

        # mid
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)

        # end
        h = self.norm_out(h)
        h = nonlinear(h)
        h = self.conv_out(h)
        multi_scale_feats.append(h)    # (32x32, z_channels) 粗语义

        return h, shapes, multi_scale_feats


@MODELS.register_module()
class Decoder(BaseModule):
    def __init__(self, *, ch, out_ch, ch_mult=(1, 2, 4, 8), num_res_block,
                 att_resolutions, dropout=0.0, resample_with_conv=True,
                 in_channels, resolution, z_channels, init_cfg=None):
        super().__init__(init_cfg)

        self.ch = ch
        self.num_res_block = num_res_block
        self.num_resolutions = len(ch_mult)
        self.resolution = resolution
        self.in_channels = in_channels

        # 最深层的分辨率和通道数
        curr_res = resolution // 2 ** (self.num_resolutions - 1)
        block_in = ch * ch_mult[self.num_resolutions - 1]

        # 入口：融合特征 → 最深层通道
        self.conv_in = torch.nn.Conv2d(in_channels,
                                       block_in,
                                       kernel_size=3,
                                       stride=1,
                                       padding=1)

        # mid
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       dropout=dropout)
        self.mid.attn_1 = Attention(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       dropout=dropout)

        # upsampling: 反向遍历 level 3,2,1,0
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            res_block = nn.ModuleList()
            att_block = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_block):
                res_block.append(ResnetBlock(in_channels=block_in,
                                             out_channels=block_out,
                                             dropout=dropout))
                block_in = block_out
                if curr_res in att_resolutions:
                    print('[*] Dec has Attn at i_level, i_block: %d, %d' % (i_level, i_block))
                    att_block.append(Attention(block_in))
            up = nn.Module()
            up.Res = res_block
            up.Attn = att_block
            if i_level != 0:
                up.UpSample = upSample(block_in, resample_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)

        # end
        self.norm_out = normalize(block_in)
        self.conv_out = torch.nn.Conv2d(block_in,
                                        out_ch,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, fused_feat, shapes):
        h = self.conv_in(fused_feat)

        # mid
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)

        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_block):
                h = self.up[i_level].Res[i_block](h)
                if len(self.up[i_level].Attn) > 0:
                    h = self.up[i_level].Attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].UpSample(h, shapes.pop())

        # end
        h = self.norm_out(h)
        h = nonlinear(h)
        h = self.conv_out(h)
        return h



@MODELS.register_module()
class MultiScaleVae(BaseModule):
    def __init__(
            self,
            encoder_cfg,
            decoder_cfg,
            fusion_vae_cfg=None,
            num_classes=18,
            expansion=8,
            init_cfg=None):
        super().__init__(init_cfg)

        self.expansion = expansion
        self.num_cls = num_classes

        self.encoder = MODELS.build(encoder_cfg)
        self.decoder = MODELS.build(decoder_cfg)
        self.class_embeds = nn.Embedding(num_classes, expansion)

        if fusion_vae_cfg:
            self.fusion_vae = MODELS.build(fusion_vae_cfg)
        self.use_fusion_vae = fusion_vae_cfg is not None

    def sample_z(self, z):
        dim = z.shape[1] // 2
        mu = z[:, :dim]
        sigma = torch.exp(z[:, dim:] / 2)
        eps = torch.randn_like(mu)
        return mu + sigma * eps, mu, sigma

    def forward_encoder(self, x):
        if x.dim() == 5:
            bs, F, H, W, D = x.shape
            x = self.class_embeds(x.long())
            x = x.reshape(bs * F, H, W, D * self.expansion).permute(0, 3, 1, 2)

        z, shapes, multi_scale_feats = self.encoder(x)
        return z, shapes, multi_scale_feats

    def forward_decoder(self, fused_feat, shapes, input_shape):
        logits = self.decoder(fused_feat, shapes)
        if len(input_shape) == 4:
            return logits

        bs, F, H, W, D = input_shape
        logits = logits.permute(0, 2, 3, 1).reshape(-1, D, self.expansion)
        template = self.class_embeds.weight.T.unsqueeze(0)
        similarity = torch.matmul(logits, template)
        return similarity.reshape(bs, F, H, W, D, self.num_cls)

    def forward(self, x, **kwargs):
        output_dict = {}

        z, shapes, ms_feats = self.forward_encoder(x)

        z_sampled, mu, sigma = self.sample_z(z)
        output_dict['z_mu'] = mu
        output_dict['z_sigma'] = sigma

        if self.use_fusion_vae:
            fused = self.fusion_vae(ms_feats, z_sampled)
        else:
            fused = z_sampled

        logits = self.forward_decoder(fused, shapes, x.shape)
        output_dict['logits'] = logits

        return output_dict

    def generate(self, fused_feat, shapes, input_shape):
        logits = self.forward_decoder(fused_feat, shapes, input_shape)
        return {'logits': logits}








































