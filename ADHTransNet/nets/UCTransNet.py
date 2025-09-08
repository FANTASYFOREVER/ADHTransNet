# -*- coding: utf-8 -*-
# @Time    : 2021/7/8 8:59 上午
# @File    : UCTransNet.py
# @Software: PyCharm
import torch.nn as nn
import torch
import torch.nn.functional as F
# import CTrans.ChannelTransformer
# import config_UCrans as config
import config as config
from nets.CTrans import ChannelTransformer
from nets.resecablock import ECABasicBlock


def get_activation(activation_type):
    activation_type = activation_type.lower()
    if hasattr(nn, activation_type):
        return getattr(nn, activation_type)()
    else:
        return nn.ReLU()

def _make_nConv(in_channels, out_channels, nb_Conv, activation='ReLU'):
    layers = []
    layers.append(ConvBatchNorm(in_channels, out_channels, activation))

    for _ in range(nb_Conv - 1):
        layers.append(ConvBatchNorm(out_channels, out_channels, activation))
    return nn.Sequential(*layers)

class ConvBatchNorm(nn.Module):
    """(convolution => [BN] => ReLU)"""

    def __init__(self, in_channels, out_channels, activation='ReLU'):
        super(ConvBatchNorm, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=3, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = get_activation(activation)

    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        return self.activation(out)

class DownBlock(nn.Module):
    """Downscaling with maxpool convolution"""
    def __init__(self, in_channels, out_channels, nb_Conv, activation='ReLU'):
        super(DownBlock, self).__init__()
        self.maxpool = nn.MaxPool2d(2)
        self.nConvs = _make_nConv(in_channels, out_channels, nb_Conv, activation)

    def forward(self, x):
        out = self.maxpool(x)
        return self.nConvs(out)
# class ResBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, stride=1, net_mode='2d'):
#         super(ResBlock, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         if net_mode == '2d':
#             conv = nn.Conv2d
#             bn = nn.BatchNorm2d
#         elif net_mode == '3d':
#             conv = nn.Conv3d
#             bn = nn.BatchNorm3d
#         else:
#             conv = None
#             bn = None
#         self.conv1 = conv(in_channels, out_channels, 3, stride=stride, padding=1)
#         self.bn1 = bn(out_channels)
#         self.relu = nn.ReLU(inplace=True)
#         self.conv2 = conv(out_channels, out_channels, 3, stride=stride, padding=1,dilation=2)
#         self.bn2 = bn(out_channels)
#         self.conv3 = conv(out_channels, out_channels, 1, stride=stride, padding=1)
#         self.bn3 = bn(out_channels)
#         self.conv4 = conv(out_channels, out_channels, 3, stride=stride, padding=1)
#         self.bn4 = bn(out_channels)
#
#         if in_channels != out_channels:
#             self.res_conv = conv(in_channels, out_channels, 1, stride=stride)
#
#     def forward(self, x):
#         if self.in_channels != self.out_channels:
#             res = self.res_conv(x)
#         else:
#             res = x
#         x = self.conv1(x)
#         x = self.bn1(x)
#         x = self.relu(x)
#         x = self.conv2(x)
#         x = self.bn2(x)
#         x = self.relu(x)
#         x = self.conv3(x)
#         x = self.bn3(x)
#         x = self.relu(x)
#         x = self.conv4(x)
#         x = self.bn4(x)
#
#
#
#         out = x + res
#         out = self.relu(out)
#
#         return out

# original_ResBlock
class ResBlock(nn.Module):
    def __init__(self, channels_in, channels_out, stride=1):
        super(ResBlock, self).__init__()
        self.channels_in = channels_in
        self.channels_out = channels_out
        self.stride = stride

        self.conv1 = nn.Conv2d(channels_in, channels_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels_out)
        self.PReLU1 = nn.PReLU()

        self.conv2 = nn.Conv2d(channels_out, channels_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels_out)

        self.extra = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(channels_out))
        self.PReLU4 = nn.PReLU()

    def forward(self, x):
        if self.channels_in != self.channels_out:
            res = self.extra(x)
        else:
            res = x

        y = self.PReLU1(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y = res + y
        out = self.PReLU4(y)
        return out
class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class CCA(nn.Module):
    """
    CCA Block
    """
    def __init__(self, F_g, F_x):
        super().__init__()
        self.mlp_x = nn.Sequential(
            Flatten(),
            nn.Linear(F_x, F_x))
        self.mlp_g = nn.Sequential(
            Flatten(),
            nn.Linear(F_g, F_x))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # channel-wise attention
        avg_pool_x = F.avg_pool2d( x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
        channel_att_x = self.mlp_x(avg_pool_x)
        avg_pool_g = F.avg_pool2d( g, (g.size(2), g.size(3)), stride=(g.size(2), g.size(3)))
        channel_att_g = self.mlp_g(avg_pool_g)
        channel_att_sum = (channel_att_x + channel_att_g)/2.0
        scale = torch.sigmoid(channel_att_sum).unsqueeze(2).unsqueeze(3).expand_as(x)
        x_after_channel = x * scale
        out = self.relu(x_after_channel)
        return out

class UpBlock_attention(nn.Module):
    def __init__(self, in_channels, out_channels, nb_Conv, activation='ReLU'):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2)
        self.coatt = CCA(F_g=in_channels//2, F_x=in_channels//2)
        self.nConvs = _make_nConv(in_channels, out_channels, nb_Conv, activation)

    def forward(self, x, skip_x):
        up = self.up(x)
        skip_x_att = self.coatt(g=up, x=skip_x)
        x = torch.cat([skip_x_att, up], dim=1)  # dim 1 is the channel dimension
        return self.nConvs(x)

class UCTransNet(nn.Module):
    def __init__(self, config,n_channels=1, n_classes=2 , img_size=32,vis=False):
    # def __init__(self, n_channels=1, n_classes=2, img_size=128, vis=False):
        super().__init__()
        self.vis = vis
        self.n_channels = n_channels
        self.n_classes = n_classes
        in_channels = config.base_channel
        self.inc = ConvBatchNorm(n_channels, in_channels)
        # self.down1 = DownBlock(in_channels, in_channels*2, nb_Conv=2)
        # self.down2 = DownBlock(in_channels*2, in_channels*4, nb_Conv=2)
        # self.down3 = DownBlock(in_channels*4, in_channels*8, nb_Conv=2)
        # self.down4 = DownBlock(in_channels*8, in_channels*8, nb_Conv=2)
        # self.down1 = ResBlock(in_channels, in_channels*2)
        # self.maxpool = nn.MaxPool2d(2)
        # self.down2 = ResBlock(in_channels*2, in_channels*4)
        # self.down3 = ResBlock(in_channels*4, in_channels*8)
        # self.down4 = ResBlock(in_channels*8, in_channels*8)
        self.down1 = ECABasicBlock(in_channels, in_channels*2)
        self.maxpool = nn.MaxPool2d(2)
        self.down2 = ECABasicBlock(in_channels*2, in_channels*4)
        self.down3 = ECABasicBlock(in_channels*4, in_channels*8)
        self.down4 = ECABasicBlock(in_channels*8, in_channels*8)
        # self.down1 = ECABottleneck(in_channels, in_channels*2)
        # self.maxpool = nn.MaxPool2d(2)
        # self.down2 = ECABottleneck(in_channels*2, in_channels*4)
        # self.down3 = ECABottleneck(in_channels*4, in_channels*8)
        # self.down4 = ECABottleneck(in_channels*8, in_channels*8)
        # self.down1 = Bottleneck(in_channels, in_channels * 2)
        # self.maxpool = nn.MaxPool2d(2)
        # self.down2 = Bottleneck(in_channels * 2, in_channels * 4)
        # self.down3 = Bottleneck(in_channels * 4, in_channels * 8)
        # self.down4 = Bottleneck(in_channels * 8, in_channels * 8)
        self.mtc = ChannelTransformer(config, vis, img_size,
                                     channel_num=[in_channels, in_channels*2, in_channels*4, in_channels*8],
                                     patchSize=config.patch_sizes)
        self.up4 = UpBlock_attention(in_channels*16, in_channels*4, nb_Conv=2)
        self.up3 = UpBlock_attention(in_channels*8, in_channels*2, nb_Conv=2)
        self.up2 = UpBlock_attention(in_channels*4, in_channels, nb_Conv=2)
        self.up1 = UpBlock_attention(in_channels*2, in_channels, nb_Conv=2)
        self.outc = nn.Conv2d(in_channels, n_classes, kernel_size=(1,1), stride=(1,1))
        self.last_activation = nn.Sigmoid() # if using BCELoss

    def forward(self, x):
        x = x.float()
        x1 = self.inc(x)

        x2 = self.down1(x1)
        x2 = self.maxpool(x2)

        x3 = self.down2(x2)
        x3 = self.maxpool(x3)

        x4 = self.down3(x3)
        x4 =self.maxpool(x4)

        x5 = self.down4(x4)
        x5 = self.maxpool(x5)



        # out1,out2,out3,out4,att_weights = self.mtc(x1,x2,x3,x4)
        x1, x2, x3, x4, att_weights = self.mtc(x1, x2, x3, x4)
        x = self.up4(x5, x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)
        if self.n_classes ==1:
            logits = self.last_activation(self.outc(x))
        else:
            logits = self.outc(x) # if nusing BCEWithLogitsLoss or class>1
            logits = nn.Softmax(1)(logits)
        if self.vis: # visualize the attention maps
            return logits, att_weights
        else:
            return logits


if __name__ == '__main__':
    with torch.no_grad():
        device = torch.device('cpu')
        config_vit = config.get_CTranS_config()
        UNet = UCTransNet(config_vit, n_channels=config.n_channels, n_classes=config.n_labels).to(device)
        UNet.train()
        # import os
        # os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        # cuda0 = torch.device('cpu')
        # x = torch.rand((1, 1, 80, 80, 11), device=cuda0)
        x = torch.rand((1, 1, 32, 32)).to(device)
        # model = VTUNet()
        UNet = UCTransNet(config_vit, n_channels=config.n_channels, n_classes=config.n_labels).to(device)
        UNet.to(device)
        y = UNet(x)
        print(y.shape)




