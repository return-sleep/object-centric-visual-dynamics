import torch
import torch.nn as nn
from src.baseline_model.modules import SpatioTemporalLSTMCell_v1

class RNN(nn.Module):
    def __init__(self, num_layers, num_hidden, configs):
        super(RNN, self).__init__()

        self.configs = configs
        self.frame_channel = configs.patchsize * \
            configs.patchsize * configs.img_channel
        self.num_layers = num_layers
        self.num_hidden = num_hidden
        cell_list = []

        width = configs.img_width // configs.patchsize
        self.MSE_criterion = nn.MSELoss()

        for i in range(num_layers):
            in_channel = self.frame_channel if i == 0 else num_hidden[i - 1]
            cell_list.append(
                SpatioTemporalLSTMCell_v1(in_channel, num_hidden[i], width, 5,
                                          1, 0)  # (in_channel, num_hidden, width, filter_size, stride, layer_norm))
            )
        self.cell_list = nn.ModuleList(cell_list)
        self.conv_last = nn.Conv2d(num_hidden[num_layers - 1], self.frame_channel,
                                   kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, frames_tensor, mask_true):
        # [batch, length, channel, height, width]
        frames = frames_tensor
        mask_true = mask_true

        batch = frames.shape[0]
        height = frames.shape[3]
        width = frames.shape[4]

        next_frames = [frames[:, 0]]
        h_t = []
        c_t = []

        for i in range(self.num_layers):
            zeros = torch.zeros([batch, self.num_hidden[i], height, width]).to(
                frames.device)
            h_t.append(zeros)
            c_t.append(zeros)

        memory = torch.zeros([batch, self.num_hidden[0], height, width]).to(
            frames.device)

        for t in range(self.configs.total_length - 1):
            # reverse schedule sampling
            if self.configs.reverse_scheduled_sampling == 1:
                if t == 0:
                    net = frames[:, t]
                else:
                    net = mask_true[:, t - 1] * frames[:, t] + \
                        (1 - mask_true[:, t - 1]) * x_gen
            else:
                if t < self.configs.input_length:
                    net = frames[:, t]
                else:
                    net = mask_true[:, t - self.configs.input_length] * frames[:, t] + \
                        (1 - mask_true[:, t -
                         self.configs.input_length]) * x_gen
            # net shape = [B C H W]
            h_t[0], c_t[0], memory = self.cell_list[0](
                net, h_t[0], c_t[0], memory)

            for i in range(1, self.num_layers):
                h_t[i], c_t[i], memory = self.cell_list[i](
                    h_t[i - 1], h_t[i], c_t[i], memory)  # memory

            x_gen = torch.tanh(self.conv_last(
                h_t[self.num_layers - 1]))  # 1x1
            next_frames.append(x_gen)

        # [batch, length, height, width, channel]
        next_frames = torch.stack(next_frames, dim=1)
        loss = self.MSE_criterion(next_frames, frames_tensor)
        return next_frames, loss
