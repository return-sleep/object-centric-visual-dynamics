#!/usr/bin/env python
# coding: utf-8
"""
reader: Huilin XU
date: 2022/7/30
description :node state auto-encoder + GCN + MLP + SpatioTemporalLSTMCell
"""

import torch
import torch.nn as nn

class MLP(nn.Module):
    """
    Functions: multiple Linear layers
    Input: [*,in_size]
    Output: [*,out_size]
    n_layer: (in-h_size) n_layer * (h_size - h_size) (h_size-out_size)
    """

    def __init__(self, in_size, h_size, out_size, n_layers, activation=nn.ReLU, batchnorm=False, n_channel=4):
        super(MLP, self).__init__()

        layer_list = []
        if batchnorm:
            layer_list.append(nn.BatchNorm1d(n_channel))

        layer_list.append(nn.Linear(in_size, h_size))
        layer_list.append(activation())
        for _ in range(n_layers):
            layer_list.append(nn.Linear(h_size, h_size))
            layer_list.append(activation())

        layer_list.append(nn.Linear(h_size, out_size))

        self.model = nn.Sequential(*layer_list)

    def forward(self, x):
        return self.model(x)

class GCN(nn.Module):
    """
    Functions: contextualize node state by graph network
    Params:
        n_layer: n+2 linear layers in MLP
    Input: [B K S=in_size]
    Output: [B K out_size]
    """

    def __init__(self, in_size, out_size, n_layers, hidden_size, activation=nn.ReLU, batchnorm=False):
        super(GCN, self).__init__()
        # in_size, out_size, hidden_size,: Ds Dp DE
        # relation-centric function : columns represent the interaction terms
        self.f = MLP(2 * in_size, hidden_size, hidden_size, n_layers,
                     activation, batchnorm, n_channel=2 * in_size)
        # object-centric
        self.g = MLP(2 * hidden_size + in_size, hidden_size,
                     out_size, n_layers, activation, batchnorm, n_channel=4)

    def forward(self, x):
        B, K, S = x.shape

        x1 = x.unsqueeze(1).repeat(1, K, 1, 1)  # B K K S receiver
        # B K K S sender interaction = K(K-1)
        x2 = x.unsqueeze(2).repeat(1, 1, K, 1)

        x12 = torch.cat([x1, x2], dim=-1)  # B K K S*2(sender+receiver)
        interactions = self.f(x12.view(B * K * K, 2 * S)
                              ).view(B, K, K, -1)  # B K K hiden_size
        E = interactions * (1 - torch.eye(K).view(1, K, K, 1).repeat(B,
                            1, 1, interactions.shape[-1]).to(x.device))  # self-causation

        E = E.sum(2)  # B K hidden_size  aggragation function: sum
        E_sum = E.sum(1).unsqueeze(1).repeat(1, K, 1)  # X( )
        # B K out_size linear layer: [anynumber H_in]
        out = self.g(torch.cat([x, E, E_sum], dim=-1))

        return out

class Encoder(nn.Module):
    """
    Input_size : B, T, K, state_size
    Output_size :  B, T, K, z_size
    """

    def __init__(self, state_size, z_size):
        super(Encoder, self).__init__()
        self.gn_encoder = GCN(in_size=state_size,
                              out_size=z_size, n_layers=0, hidden_size=32)

    def forward(self, x):
        B, T, K, S = x.shape
        z = self.gn_encoder(x.contiguous().view(B * T, K, S))
        z = z.view(B, T, K, -1)
        return z

class Decoder_independent(nn.Module):
    """
    Funtion: GCN independent process and project predictions to original keypoint space
    Input: [B T K input_size = z_size]
    Output: [B T K output_size = state_size]
    """

    def __init__(self, state_size, z_size):
        super(Decoder_independent, self).__init__()
        self.gn_decoder = GCN(
            in_size=z_size, out_size=state_size, n_layers=0, hidden_size=32)

    def forward(self, x):
        B, T, K, S = x.shape
        z = self.gn_decoder(x.contiguous().view(B * T, K, S))
        z = z.view(B, T, K, -1)
        return z

class Decoder(nn.Module):
    """
    Funtion: GRN+GCN temporally process and project predictions to original keypoint space
    Input: [B T K input_size = z_size]
    Output: [B T K output_size = state_size]
    """

    def __init__(self, state_size, z_size):
        super(Decoder, self).__init__()
        self.gn_decoder = GCN(
            in_size=z_size, out_size=state_size, n_layers=0, hidden_size=32)
        # rnn h_0 default to zeros
        self.rnn_decoder = nn.GRU(
            input_size=z_size, hidden_size=z_size, num_layers=1, batch_first=True)

    def forward(self, x):
        B, T, K, S = x.shape
        x = x.transpose(1, 2).reshape(B * K, T, -1)  # [B*K T z_size]
        # temporally process
        z, _ = self.rnn_decoder(x)  # [B*K T z_size] h(t) 0
        z = z.view(B, K, T, -1).transpose(1, 2)  # [B T K z_size]
        # contextualization with a graph network
        x = self.gn_decoder(z.reshape(B * T, K, -1)
                            ).reshape(B, T, K, -1)  # [B T K state_size]
        return x

class SpatioTemporalLSTMCell(nn.Module):
    """
 Predrnnv2 SpatioTemporalLSTMCell
"""

    def __init__(self, in_channel, num_hidden, width, filter_size, stride, layer_norm):
        super(SpatioTemporalLSTMCell, self).__init__()

        self.num_hidden = num_hidden
        self.padding = filter_size // 2
        self._forget_bias = 1.0
        if layer_norm:
            self.conv_x = nn.Sequential(
                nn.Conv2d(in_channel, num_hidden * 7, kernel_size=filter_size, stride=stride, padding=self.padding,
                          bias=False),
                nn.LayerNorm([num_hidden * 7, width, width])
            )
            self.conv_h = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 4, kernel_size=filter_size, stride=stride, padding=self.padding,
                          bias=False),
                nn.LayerNorm([num_hidden * 4, width, width])
            )
            self.conv_m = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 3, kernel_size=filter_size, stride=stride, padding=self.padding,
                          bias=False),
                nn.LayerNorm([num_hidden * 3, width, width])
            )
            self.conv_o = nn.Sequential(
                nn.Conv2d(num_hidden * 2, num_hidden, kernel_size=filter_size, stride=stride, padding=self.padding,
                          bias=False),
                nn.LayerNorm([num_hidden, width, width])
            )
        else:
            self.conv_x = nn.Sequential(
                nn.Conv2d(in_channel, num_hidden * 7, kernel_size=filter_size, stride=stride, padding=self.padding,
                          bias=False),
            )
            self.conv_h = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 4, kernel_size=filter_size, stride=stride, padding=self.padding,
                          bias=False),
            )
            self.conv_m = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 3, kernel_size=filter_size, stride=stride, padding=self.padding,
                          bias=False),
            )
            self.conv_o = nn.Sequential(
                nn.Conv2d(num_hidden * 2, num_hidden, kernel_size=filter_size, stride=stride, padding=self.padding,
                          bias=False),
            )
        self.conv_last = nn.Conv2d(
            num_hidden * 2, num_hidden, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x_t, h_t, c_t, m_t):
        x_concat = self.conv_x(x_t)
        h_concat = self.conv_h(h_t)
        m_concat = self.conv_m(m_t)
        i_x, f_x, g_x, i_x_prime, f_x_prime, g_x_prime, o_x = torch.split(
            x_concat, self.num_hidden, dim=1)
        i_h, f_h, g_h, o_h = torch.split(h_concat, self.num_hidden, dim=1)
        i_m, f_m, g_m = torch.split(m_concat, self.num_hidden, dim=1)

        i_t = torch.sigmoid(i_x + i_h)
        f_t = torch.sigmoid(f_x + f_h + self._forget_bias)
        g_t = torch.tanh(g_x + g_h)

        delta_c = i_t * g_t
        c_new = f_t * c_t + delta_c

        i_t_prime = torch.sigmoid(i_x_prime + i_m)
        f_t_prime = torch.sigmoid(f_x_prime + f_m + self._forget_bias)
        g_t_prime = torch.tanh(g_x_prime + g_m)

        delta_m = i_t_prime * g_t_prime
        m_new = f_t_prime * m_t + delta_m

        mem = torch.cat((c_new, m_new), 1)
        o_t = torch.sigmoid(o_x + o_h + self.conv_o(mem))
        h_new = o_t * torch.tanh(self.conv_last(mem))

        return h_new, c_new, m_new, delta_c, delta_m

class SpatioTemporalLSTMCell_v1(nn.Module):
    """
 Predrnnv1 SpatioTemporalLSTMCell
"""

    def __init__(self, in_channel, num_hidden, width, filter_size, stride, layer_norm):
        super(SpatioTemporalLSTMCell_v1, self).__init__()

        self.num_hidden = num_hidden
        self.padding = filter_size // 2
        self._forget_bias = 1.0
        if layer_norm:
            self.conv_x = nn.Sequential(
                nn.Conv2d(in_channel, num_hidden * 7, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
                nn.LayerNorm([num_hidden * 7, width, width])
            )
            self.conv_h = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 4, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
                nn.LayerNorm([num_hidden * 4, width, width])
            )
            self.conv_m = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 3, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
                nn.LayerNorm([num_hidden * 3, width, width])
            )
            self.conv_o = nn.Sequential(
                nn.Conv2d(num_hidden * 2, num_hidden, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
                nn.LayerNorm([num_hidden, width, width])
            )
        else:
            self.conv_x = nn.Sequential(
                nn.Conv2d(in_channel, num_hidden * 7, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
            )
            self.conv_h = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 4, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
            )
            self.conv_m = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 3, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
            )
            self.conv_o = nn.Sequential(
                nn.Conv2d(num_hidden * 2, num_hidden, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
            )
        self.conv_last = nn.Conv2d(
            num_hidden * 2, num_hidden, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x_t, h_t, c_t, m_t):
        x_concat = self.conv_x(x_t)
        h_concat = self.conv_h(h_t)
        m_concat = self.conv_m(m_t)
        i_x, f_x, g_x, i_x_prime, f_x_prime, g_x_prime, o_x = torch.split(
            x_concat, self.num_hidden, dim=1)
        i_h, f_h, g_h, o_h = torch.split(h_concat, self.num_hidden, dim=1)
        i_m, f_m, g_m = torch.split(m_concat, self.num_hidden, dim=1)

        i_t = torch.sigmoid(i_x + i_h)  # 4.2
        f_t = torch.sigmoid(f_x + f_h + self._forget_bias)  # 4.2
        g_t = torch.tanh(g_x + g_h)  # 4.1

        c_new = f_t * c_t + i_t * g_t

        i_t_prime = torch.sigmoid(i_x_prime + i_m)  # 4.6
        f_t_prime = torch.sigmoid(f_x_prime + f_m + self._forget_bias)
        g_t_prime = torch.tanh(g_x_prime + g_m)

        m_new = f_t_prime * m_t + i_t_prime * g_t_prime  # 4.8

        mem = torch.cat((c_new, m_new), 1)  # 4.10
        o_t = torch.sigmoid(o_x + o_h + self.conv_o(mem))  # 4.9
        h_new = o_t * torch.tanh(self.conv_last(mem))  # 4.10

        return h_new, c_new, m_new

class ConfoundersModule(nn.Module):
    """
    Input: [B,T,K,S]
    Output: [B K cf_size]
    """

    def __init__(self, state_size, cf_size=32, n_layers=2, hidden_size=32, emb_size=128):
        super(ConfoundersModule, self).__init__()

        self.gn_ab = GCN(in_size=state_size, out_size=emb_size, n_layers=n_layers, hidden_size=hidden_size,
                         batchnorm=False)
        self.rnn_ab = nn.GRU(emb_size, cf_size, num_layers=2, batch_first=True)

    def forward(self, x):
        B, T, K, S = x.shape

        # [B, T, K, S] -> [B*T, K, S] -> [B*T, K, emb_size] -> [B,T,K, emb_size]
        embeddings = self.gn_ab(x.contiguous().view(
            B * T, K, S)).view(B, T, K, -1)
        # [B*K,T, emb_size]
        embeddings = embeddings.transpose(1, 2).reshape(B * K, T, -1)
        # B*K T cf_size
        output, _ = self.rnn_ab(embeddings)
        # B K T cf_size -> B K cf_size
        U = output.view(B, K, T, -1)[:, :, -1]
        return U

class DynamicModule(nn.Module):  # encoder_embedding(z_size) + cf(cf_size)
    def __init__(self, state_size, cf_size, n_layers, hidden_size, emb_size, n_gn):
        super(DynamicModule, self).__init__()

        gns = [GCN(in_size=state_size + cf_size, out_size=emb_size, n_layers=n_layers, hidden_size=hidden_size,
                   batchnorm=False)]
        for _ in range(1, n_gn):  # n_gn = 1 GN
            gns.append(GCN(in_size=emb_size, out_size=emb_size, n_layers=n_layers, hidden_size=hidden_size,
                           batchnorm=False))

        self.gn_cd = nn.ModuleList(gns)
        self.rnn_cd = nn.GRU(emb_size, emb_size,
                             num_layers=2, batch_first=True)  # T=1 GRU GRUCell
        self.linear_cd = nn.Linear(emb_size, state_size, bias=False)

    def forward(self, inpt, hidden_cd):
        B, K, S = inpt.shape

        # B, K, S -> B, K, emb_size=128
        embedding = self.gn_cd[0](inpt)  # nn.Moudlelist
        for i in range(1, len(self.gn_cd) - 1):  # len(self.gn_cd) = n_gn
            embedding = self.gn_cd[i](embedding)

        if len(self.gn_cd) > 1:
            embedding = self.gn_cd[-1](embedding)

        embedding = embedding.view(B * K, 1, -1)  # [B*K 1 emb_size]

        if hidden_cd is None:
            output, hidden_cd = self.rnn_cd(embedding)
        else:  # [B*K 1 emb_size] [B*K num_layer=2 embsize]
            output, hidden_cd = self.rnn_cd(
                embedding, hidden_cd)  # hidden zeros
        # [B*K 1 emb_size] -> [B*K emb_size] -> [B*K z_size] -> [B K z_size]
        delta = self.linear_cd(output[:, 0]).view(B, K, -1)
        return delta, hidden_cd

class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose=False, act_norm=False):
        super(BasicConv2d, self).__init__()
        self.act_norm = act_norm
        if not transpose:
            self.conv = nn.Conv2d(
                in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        else:
            self.conv = nn.ConvTranspose2d(
                in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, output_padding=stride // 2)
        self.norm = nn.GroupNorm(2, out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        y = self.conv(x)
        if self.act_norm:
            y = self.act(self.norm(y))
        return y

class ConvSC(nn.Module):
    def __init__(self, C_in, C_out, stride, transpose=False, act_norm=True):
        super(ConvSC, self).__init__()
        if stride == 1:
            transpose = False
        self.conv = BasicConv2d(C_in, C_out, kernel_size=3, stride=stride,
                                padding=1, transpose=transpose, act_norm=act_norm)

    def forward(self, x):
        y = self.conv(x)
        return y

class GroupConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, act_norm=False):
        super(GroupConv2d, self).__init__()
        self.act_norm = act_norm
        if in_channels % groups != 0:
            groups = 1
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              stride=stride, padding=padding, groups=groups)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.activate = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        y = self.conv(x)
        if self.act_norm:
            y = self.activate(self.norm(y))
        return y

class Inception(nn.Module):
    def __init__(self, C_in, C_hid, C_out, incep_ker=[3, 5, 7, 11], groups=8):
        super(Inception, self).__init__()
        # 64 128 256 [3, 5, 7, 11] 8
        self.conv1 = nn.Conv2d(C_in, C_hid, kernel_size=1, stride=1, padding=0)
        #print(C_in, C_hid, 1, 1, 0)
        layers = []
        for ker in incep_ker:
            layers.append(GroupConv2d(C_hid, C_out, kernel_size=ker,
                          stride=1, padding=ker//2, groups=groups, act_norm=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        #print('x shape:', x.shape)
        y = 0
        for layer in self.layers:
            y += layer(x)
            #print('y shape:', y.shape)
        return y
