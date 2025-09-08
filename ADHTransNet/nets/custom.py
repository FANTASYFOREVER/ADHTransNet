#!/usr/bin/env python
# -*- coding:utf-8 -*-
import torch.nn.functional as F
import math
import numpy as np
import torch
from torch import nn
from nets.CTrans import ChannelTransformer
import config_UCrans as config
from nets.resecablock import ECABasicBlock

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

class ConvBNReLU(nn.Module):
    def __init__(self,
                 c_in,
                 c_out,
                 kernel_size,
                 stride=1,
                 padding=1,
                 activation=True):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(c_in,
                              c_out,
                              kernel_size=kernel_size,
                              stride=stride,
                              padding=padding,
                              bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU()
        self.activation = activation

    def forward(self, x):
        x = self.conv(x)  # (1,128,16,16)
        x = self.bn(x)
        if self.activation:
            x = self.relu(x)
        return x


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            ConvBNReLU(cin, cout, 3, 1, padding=1),
            ConvBNReLU(cout, cout, 3, stride=1, padding=1, activation=False))
        self.conv1 = nn.Conv2d(cout, cout, 1)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = self.conv(x)
        h = x
        x = self.conv1(x)
        x = self.bn(x)
        x = h + x
        x = self.relu(x)
        return x


class U_encoder(nn.Module):
    def __init__(self):
        super(U_encoder, self).__init__()
        self.res1 = DoubleConv(1, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.res2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.res3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.convb = nn.Conv2d(128, 256, 1)


        self.down1 = ECABasicBlock(64, 64 * 2)
        self.down2 = ECABasicBlock(64 * 2, 64 * 4)
        self.maxpool = nn.MaxPool2d(2)

    def forward(self, x):
        features = []
        x1 = self.res1(x)  # (1,64,32,32)
        features.append(x1)
        x2 = self.down1(x1)  # (1,128,32,32)
        x2 = self.maxpool(x2)  # (1,128,16,16)
        features.append(x2)
        x3 = self.down2(x2)  # (1,256,16,16)
        x3 = self.maxpool(x3)  # (1,256,8,8)

        # features = []
        # x = self.res1(x)  # (1,64,32,32)
        # features.append(x)
        # x = self.pool1(x)
        #
        # x = self.res2(x)  # (1,128,16,16)
        # features.append(x)
        # x = self.pool2(x)  # (1,128,8,8)
        # x = self.convb(x)  # (1,256,8,8)
        return x3, features


class U_decoder(nn.Module):
    def __init__(self):
        super(U_decoder, self).__init__()
        self.trans1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.res1 = DoubleConv(256, 128)
        self.trans2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.res2 = DoubleConv(128, 64)
        self.trans3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.res3 = DoubleConv(128, 64)

        self.coatt1 = CCA(F_g=128, F_x=128)
        self.coatt2 = CCA(F_g=64, F_x=64)
    def forward(self, x, feature):

        x = self.trans1(x)  # (56, 56, 256)  (1,126,16,16)
        skip_x_att1 = self.coatt1(g=x, x=feature[1])  # (128,16,16)
        # x = torch.cat((feature[1], x), dim=1)  # (1,128*2,16,16)
        # x = self.res1(x)  # (56, 56, 256)  (1,128,16,16)
        x = self.trans2(skip_x_att1)  # (112, 112, 128)  (1,64,32,32)
        # x = torch.cat((feature[0], x), dim=1)  # (1,128,32,32)
        # x = self.res2(x)  # (112, 112, 128)  (1,128,112,112)
        skip_x_att2 = self.coatt2(g=x, x=feature[0])
        # x = self.trans3(x)  # (224, 224, 64)  (1,64,224,224)
        # x = torch.cat((feature[0], x), dim=1)  # (1,64*2,224,224)
        # x = self.res3(x)  # (1,64,224,224)
        return skip_x_att2


class MEAttention(nn.Module):
    def __init__(self, dim, configs):
        super(MEAttention, self).__init__()
        self.num_heads = configs["head"]
        self.coef = 4
        self.query_liner = nn.Linear(dim, dim * self.coef)
        self.num_heads = self.coef * self.num_heads
        self.k = 256 // self.coef
        self.linear_0 = nn.Linear(dim * self.coef // self.num_heads, self.k)
        self.linear_1 = nn.Linear(self.k, dim * self.coef // self.num_heads)

        self.proj = nn.Linear(dim * self.coef, dim)

    def forward(self, x):
        B, N, C = x.shape
        x = self.query_liner(x)
        x = x.view(B, N, self.num_heads, -1).permute(0, 2, 1,
                                                     3)  #(1, 32, 784, 32)

        attn = self.linear_0(x)  # (1,32,784,64)

        attn = attn.softmax(dim=-2)
        attn = attn / (1e-9 + attn.sum(dim=-1, keepdim=True))

        x = self.linear_1(attn).permute(0, 2, 1, 3).reshape(B, N, -1)  # (1,784,1024)

        x = self.proj(x)  # (1,784,256)

        return x


class Attention(nn.Module):
    def __init__(self, dim, configs, axial=False):
        super(Attention, self).__init__()
        self.axial = axial
        self.dim = dim
        self.num_head = configs["head"]
        self.attention_head_size = int(self.dim / configs["head"])
        self.all_head_size = self.num_head * self.attention_head_size

        self.query_layer = nn.Linear(self.dim, self.all_head_size)
        self.key_layer = nn.Linear(self.dim, self.all_head_size)
        self.value_layer = nn.Linear(self.dim, self.all_head_size)

        self.out = nn.Linear(self.dim, self.dim)
        self.softmax = nn.Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_head, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, x):  # (1,7,7,16,256)
        # first row and col attention
        if self.axial:
            # row attention (single head attention)
            b, h, w, c = x.shape
            mixed_query_layer = self.query_layer(x)  # (1,7,7,256)
            mixed_key_layer = self.key_layer(x)  # (1,7,7,256)
            mixed_value_layer = self.value_layer(x)  # (1,7,7,256)

            query_layer_x = mixed_query_layer.view(b * h, w, -1)  # (7,7,256)
            key_layer_x = mixed_key_layer.view(b * h, w, -1).transpose(-1, -2)  # (7,256,7)
            attention_scores_x = torch.matmul(query_layer_x,
                                              key_layer_x)  # (b*h, w, w, c)  (7,7,7)
            attention_scores_x = attention_scores_x.view(b, -1, w,
                                                         w)  # (b, h, w, w)  # (1,7,7,7)

            # col attention  (single head attention)
            query_layer_y = mixed_query_layer.permute(0, 2, 1,
                                                      3).contiguous().view(
                                                          b * w, h, -1)  # (7,7,256)
            key_layer_y = mixed_key_layer.permute(
                0, 2, 1, 3).contiguous().view(b * w, h, -1).transpose(-1, -2)  # (7,256,7)
            attention_scores_y = torch.matmul(query_layer_y,
                                              key_layer_y)  # (b*w, h, h, c)  # (7,7,7)
            attention_scores_y = attention_scores_y.view(b, -1, h,
                                                         h)  # (b, w, h, h) (1,7,7,7)

            return attention_scores_x, attention_scores_y, mixed_value_layer

        else:

            mixed_query_layer = self.query_layer(x)  # (1,7,7,16,256)
            mixed_key_layer = self.key_layer(x)  # (1,7,7,16,256)
            mixed_value_layer = self.value_layer(x)  # (1,7,7,16,256)

            query_layer = self.transpose_for_scores(mixed_query_layer).permute(
                0, 1, 2, 4, 3, 5).contiguous()  # (b, p, p, head, n, c)  (1,7,7,8,16,32)
            key_layer = self.transpose_for_scores(mixed_key_layer).permute(
                0, 1, 2, 4, 3, 5).contiguous()  # (1,7,7,8,16,32)
            value_layer = self.transpose_for_scores(mixed_value_layer).permute(
                0, 1, 2, 4, 3, 5).contiguous()  # (1,7,7,8,16,32)

            attention_scores = torch.matmul(query_layer,
                                            key_layer.transpose(-1, -2))  # (1,7,7,8,16,16)
            attention_scores = attention_scores / math.sqrt(
                self.attention_head_size)
            atten_probs = self.softmax(attention_scores)

            context_layer = torch.matmul(
                atten_probs, value_layer)  # (b, p, p, head, win, h)  # (1,7,7,8,16,32)
            context_layer = context_layer.permute(0, 1, 2, 4, 3,
                                                  5).contiguous()  # (1,7,7,16,8,32)
            new_context_layer_shape = context_layer.size()[:-2] + (
                self.all_head_size, )
            context_layer = context_layer.view(*new_context_layer_shape)  # (1,7,7,16,256)
            attention_output = self.out(context_layer)

        return attention_output


class WinAttention(nn.Module):
    def __init__(self, configs, dim):
        super(WinAttention, self).__init__()
        self.window_size = configs["win_size"]
        self.attention = Attention(dim, configs)

    def forward(self, x):
        b, n, c = x.shape
        h, w = int(np.sqrt(n)), int(np.sqrt(n))
        x = x.permute(0, 2, 1).contiguous().view(b, c, h, w)  # (1,256,28,28)
        if h % self.window_size != 0:
            right_size = h + self.window_size - h % self.window_size
            new_x = torch.zeros((b, c, right_size, right_size))
            new_x[:, :, 0:x.shape[2], 0:x.shape[3]] = x[:]
            new_x[:, :, x.shape[2]:,
                  x.shape[3]:] = x[:, :, (x.shape[2] - right_size):,
                                   (x.shape[3] - right_size):]
            x = new_x
            b, c, h, w = x.shape
        x = x.view(b, c, h // self.window_size, self.window_size,
                   w // self.window_size, self.window_size)  # (1,256,7,4,7,4)
        x = x.permute(0, 2, 4, 3, 5,
                      1).contiguous().view(b, h // self.window_size,
                                           w // self.window_size,
                                           self.window_size * self.window_size,
                                           c).cuda()  # (1,7,7,16,256)
        x = self.attention(x)  # (b, p, p, win, h)  (1,7,7,16,256)
        return x


class DlightConv(nn.Module):
    def __init__(self, dim, configs):
        super(DlightConv, self).__init__()
        self.linear = nn.Linear(dim, configs["win_size"] * configs["win_size"])
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        h = x  # (1,7,7,16,256)
        avg_x = torch.mean(x, dim=-2)  # (b, n, n, 1, h)  (1,7,7,256)
        x_prob = self.softmax(self.linear(avg_x))  # (b, n, n, win)  (1,7,7,16)

        x = torch.mul(h,
                      x_prob.unsqueeze(-1))  # (b, p, p, 16, h) (b, p, p, 16)   (1,7,7,16,256)
        x = torch.sum(x, dim=-2)  # (b, n, n, 1, h)  (1,7,7,256)
        return x


class GaussianTrans(nn.Module):
    def __init__(self):
        super(GaussianTrans, self).__init__()
        self.bias = nn.Parameter(-torch.abs(torch.randn(1)))
        self.shift = nn.Parameter(torch.abs(torch.randn(1)))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x, atten_x_full, atten_y_full, value_full = x  # atten_x_full(b, h, w, w, c)   atten_y_full(b, w, h, h, c) value_full(b, h, w, c)
        new_value_full = torch.zeros_like(value_full)  # (1,7,7,256)

        for r in range(x.shape[1]):  # row
            for c in range(x.shape[2]):  # col
                atten_x = atten_x_full[:, r, c, :]  # (b, w)
                atten_y = atten_y_full[:, c, r, :]  # (b, h)

                dis_x = torch.tensor([(h - c)**2 for h in range(x.shape[2])
                                      ]).cuda()  # (b, w)
                dis_y = torch.tensor([(w - r)**2 for w in range(x.shape[1])
                                      ]).cuda()  # (b, h)

                dis_x = -(self.shift * dis_x + self.bias).cuda()
                dis_y = -(self.shift * dis_y + self.bias).cuda()

                atten_x = self.softmax(dis_x + atten_x)  # (1,7)
                atten_y = self.softmax(dis_y + atten_y)  # (1,7)

                new_value_full[:, r, c, :] = torch.sum(
                    atten_x.unsqueeze(dim=-1) * value_full[:, r, :, :] +
                    atten_y.unsqueeze(dim=-1) * value_full[:, :, c, :],
                    dim=-2)  # (1,7,7,256)
        return new_value_full


class CSAttention(nn.Module):
    def __init__(self, dim, configs):
        super(CSAttention, self).__init__()
        self.win_atten = WinAttention(configs, dim)
        self.dlightconv = DlightConv(dim, configs)
        self.global_atten = Attention(dim, configs, axial=True)
        self.gaussiantrans = GaussianTrans()
        #self.conv = nn.Conv2d(dim, dim, 3, padding=1)
        #self.maxpool = nn.MaxPool2d(2)
        self.up = nn.UpsamplingBilinear2d(scale_factor=4)
        self.queeze = nn.Conv2d(2 * dim, dim, 1)

    def forward(self, x):
        '''

        :param x: size(b, n, c)
        :return:
        '''
        origin_size = x.shape  # (1,28*28,256)
        _, origin_h, origin_w, _ = origin_size[0], int(np.sqrt(
            origin_size[1])), int(np.sqrt(origin_size[1])), origin_size[2]  # 28,28
        x = self.win_atten(x)  # (b, p, p, win, h)  (1,7,7,16,256)
        b, p, p, win, c = x.shape
        h = x.view(b, p, p, int(np.sqrt(win)), int(np.sqrt(win)),
                   c).permute(0, 1, 3, 2, 4, 5).contiguous()  # (1,7,4,7,4,256)
        h = h.view(b, p * int(np.sqrt(win)), p * int(np.sqrt(win)),
                   c).permute(0, 3, 1, 2).contiguous()  # (b, c, h, w) (1,256,28,28)

        x = self.dlightconv(x)  # (b, n, n, h)  (1,7,7,256)
        atten_x, atten_y, mixed_value = self.global_atten(
            x)  # (atten_x, atten_y, value)  (1,7,7,7) (1,7,7,7) (1,7,7,256)
        gaussian_input = (x, atten_x, atten_y, mixed_value)
        x = self.gaussiantrans(gaussian_input)  # (b, h, w, c)  (1,7,7,256)
        x = x.permute(0, 3, 1, 2).contiguous()  # (1,256,7,7)

        x = self.up(x)  # (1,256,28,28)
        x = self.queeze(torch.cat((x, h), dim=1)).permute(0, 2, 3,
                                                          1).contiguous()  # (1,28,28,256)
        x = x[:, :origin_h, :origin_w, :].contiguous()
        x = x.view(b, -1, c)  # (1,784,256)

        return x


class EAmodule(nn.Module):
    def __init__(self, dim):
        super(EAmodule, self).__init__()
        self.SlayerNorm = nn.LayerNorm(dim, eps=1e-6)
        self.ElayerNorm = nn.LayerNorm(dim, eps=1e-6)
        self.CSAttention = CSAttention(dim, configs)
        self.EAttention = MEAttention(dim, configs)

    def forward(self, x):
        h = x  # (B, N, H) (1,28*28,256)
        x = self.SlayerNorm(x)

        x = self.CSAttention(x)  # padding 到right_size  (1,28*28,256)
        x = h + x

        h = x
        x = self.ElayerNorm(x)

        x = self.EAttention(x)
        x = h + x  # (1,784,256)

        return x


class DecoderStem(nn.Module):
    def __init__(self):
        super(DecoderStem, self).__init__()
        self.block = U_decoder()

    def forward(self, x, features):
        x = self.block(x, features)
        return x


class Stem(nn.Module):
    def __init__(self):
        super(Stem, self).__init__()
        self.model = U_encoder()
        self.trans_dim = ConvBNReLU(256, 256, 1, 1, 0)  #out_dim, model_dim
        self.position_embedding = nn.Parameter(torch.zeros((1, 64, 256)))

    def forward(self, x):

        x, features = self.model(x)  # (1, 256, 8, 8)
        x = self.trans_dim(x)  # (B, C, H, W) (1, 128, 16, 16)
        x = x.flatten(2)  # (B, H, N)  (1, 256, 8*8)
        x = x.transpose(-2, -1)  #  (B, N, H)
        x = x + self.position_embedding
        return x, features  #(B, N, H)


class encoder_block(nn.Module):
    def __init__(self, dim):
        super(encoder_block, self).__init__()
        self.block = nn.ModuleList([
            EAmodule(dim),
            EAmodule(dim),
            ConvBNReLU(dim, dim * 2, 2, stride=2, padding=0)
        ])

    def forward(self, x):  # (1,256,128)
        x = self.block[0](x)  # (1,784,256)
        x = self.block[1](x)  # (1,784,256)
        B, N, C = x.shape
        h, w = int(np.sqrt(N)), int(np.sqrt(N))
        x = x.view(B, h, w, C).permute(0, 3, 1,
                                       2)  # (1, 256, 28, 28) B, C, H, W
        skip = x  # (1,256,28,28)
        x = self.block[2](x)  # (14, 14, 256)  (1,512,14,14)
        return x, skip


class decoder_block(nn.Module):
    def __init__(self, dim, flag, x_channals, skip_channals):
        super(decoder_block, self).__init__()
        self.flag = flag
        self.coatt1 = CCA(F_g=x_channals, F_x=skip_channals)
        if not self.flag:
            self.block = nn.ModuleList([
                nn.ConvTranspose2d(dim,
                                   dim // 2,
                                   kernel_size=2,
                                   stride=2,
                                   padding=0),
                nn.Conv2d(dim, dim // 2, kernel_size=1, stride=1),
                EAmodule(dim // 2),
                EAmodule(dim // 2)
            ])
        else:
            self.block = nn.ModuleList([
                nn.ConvTranspose2d(dim,
                                   dim // 2,
                                   kernel_size=2,
                                   stride=2,
                                   padding=0),
                EAmodule(dim),
                EAmodule(dim)
            ])

    def forward(self, x, skip):
        if not self.flag:
            x = self.block[0](x)  # (1,512,4,4)
            skip_x_att = self.coatt1(g=x, x=skip)
            # x = torch.cat((x, skip), dim=1)  # (1,1024,14,14)
            # x = self.block[1](x)  # (1,512,14,14)
            x = skip_x_att.permute(0, 2, 3, 1)  # (1,14,14,512)
            B, H, W, C = x.shape
            x = x.view(B, -1, C)  # (1,196,512)
            x = self.block[2](x)  # (1,196,512)
            x = self.block[3](x)  # (1,196,512)
        else:
            x = self.block[0](x)  # (1,256,28,28)
            x = torch.cat((x, skip), dim=1)  # (1,512,28,28)
            x = x.permute(0, 2, 3, 1)
            B, H, W, C = x.shape
            x = x.view(B, -1, C)  # (1,784,512)
            x = self.block[1](x)  # (1,784,512)
            x = self.block[2](x)  # (1,784,512)
        return x


class MTUNet(nn.Module):
    def __init__(self, config, out_ch=4, img_size=32,vis=False):
        super(MTUNet, self).__init__()
        # self.config = config
        in_channels = config.base_channel
        self.stem = Stem()
        self.encoder = nn.ModuleList()
        self.bottleneck = nn.Sequential(EAmodule(configs["bottleneck"]),
                                        EAmodule(configs["bottleneck"]))
        self.decoder = nn.ModuleList()

        self.decoder_stem = DecoderStem()
        for i in range(len(configs["encoder"])):
            dim = configs["encoder"][i]
            self.encoder.append(encoder_block(dim))
        for i in range(len(configs["decoder"]) - 1):
            dim = configs["decoder"][i]
            self.decoder.append(decoder_block(dim, False, x_channals=512, skip_channals=512))
        self.decoder.append(decoder_block(configs["decoder"][-1], False, x_channals=256, skip_channals= 256))
        self.SegmentationHead = nn.Conv2d(64, out_ch, 1)
        self.mtc = ChannelTransformer(config, vis, img_size,
                                     channel_num=[in_channels, in_channels*2, in_channels*4, in_channels*8],
                                     patchSize=config.patch_sizes)

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 1, 1, 1)
        x, features = self.stem(x)  #(B, N, C) (1, 256, 128)
        skips = []
        for i in range(len(self.encoder)):
            x, skip = self.encoder[i](x)
            skips.append(skip)
            B, C, H, W = x.shape  #  (1, 512, 14, 14)
            x = x.permute(0, 2, 3, 1).contiguous().view(B, -1, C)  # (B, N, C)
        x = self.bottleneck(x)  # (1, 25, 1024)
        B, N, C = x.shape
        x = x.view(B, int(np.sqrt(N)), -1, C).permute(0, 3, 1, 2)  # (1,1024,7,7)
        out1, out2, out3, out4, att_weights = self.mtc(features[0], features[1],skips[0], skips[1])
        out_features = (out1, out2)
        out_skips = (out3, out4)
        for i in range(len(self.decoder)):
            x = self.decoder[i](x,
                                out_skips[len(self.decoder) - i - 1])  # (B, N, C)  (1,196,512)
            B, N, C = x.shape
            x = x.view(B, int(np.sqrt(N)), int(np.sqrt(N)),
                       C).permute(0, 3, 1, 2)  # (1,512,14,14)

        x = self.decoder_stem(x, out_features)  # (1,64,32,32)
        x = self.SegmentationHead(x)  # (1,2,224,224)
        x = nn.Softmax(1)(x)
        return x


configs = {
    "win_size": 4,
    "head": 8,
    "axis": [28, 16, 8],
    "encoder": [256, 512],
    "bottleneck": 1024,
    "decoder": [1024, 512],
    "decoder_stem": [(256, 512), (256, 256), (128, 64), 32]
}


if __name__ == '__main__':
    with torch.no_grad():
        device = torch.device('cuda:0')
        torch.cuda.set_device('cuda:0')
        config_vit = config.get_CTranS_config()
        x = torch.rand((1, 1, 32, 32)).to(device)
        # model = VTUNet()
        UNet = MTUNet(config_vit, out_ch=2).to(device)
        # UNet.to(device)
        y = UNet(x)
        print(y.shape)