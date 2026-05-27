#model

base_channels = 64
z_channels = 64
fused_dim = 256
resolution = 256
ch_mult = (1,2,4,8)
num_res_block = 2

model = dict(
    type = 'MultiScaleVae',
    encoder_cfg = dict(
        type = 'Encoder',
        ch = base_channels,
        ch_mult = ch_mult,
        num_res_block = num_res_block,
        att_resolutions = (64,32),
        dropout = 0.0,
        resample_with_conv = True,
        in_channels = 3,
        resolution = resolution,
        z_channels = z_channels,
        double_z = True,
    ),
    decoder_cfg = dict(
        type = 'Decoder',
        ch = base_channels,
        ch_mult = ch_mult,
        out_ch = 3,
        num_res_block = num_res_block,
        att_resolutions = (64,32),
        dropout = 0.0,
        resample_with_conv = True,
        in_channels = fused_dim,
        resolution = resolution,
        z_channels = z_channels,
    ),
    fusion_vae_cfg = dict(
        type = 'Fusion',
        ms_channels = [base_channels*2, base_channels*4, 2*z_channels],
        latent_dim = z_channels,
        fused_dim = fused_dim,
    ),
    num_classes = 18,
    expansion = 8,
)

#data
data_root = 'Japan/split'
image_size = 256
batch_size = 8

train_data = dict(
    root = data_root,
    split = 'train',
    image_size = image_size,
)

val_data = dict(
    root = data_root,
    split = 'val',
    image_size = image_size,
)


#train
epochs = 100
lr = 1e-4
kl_weight = 0.001

optimizer = dict(type='Adam', lr=lr, weight_decay=1e-5)





