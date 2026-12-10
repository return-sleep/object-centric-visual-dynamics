import torch
import torch.nn as nn

class ConvLSTM_Cell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias=1):
        """
        input_shape: (int, int)
            Height and width of input tensor as (height, width).
        input_dim: int
            Number of channels of input tensor.
        hidden_dim: int
            Number of channels of hidden state.
        kernel_size: (int, int)
            Size of the convolutional kernel.
        bias: bool
            Whether or not to add the bias.
        """
        super(ConvLSTM_Cell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.bias = bias

        self.conv = nn.Conv2d(in_channels=self.input_dim + self.hidden_dim,
                              out_channels=4 * self.hidden_dim,
                              kernel_size=self.kernel_size,
                              padding=self.padding, bias=self.bias)

    # we implement LSTM that process only one timestep
    def forward(self, x, hidden):  # x [batch, hidden_dim, width, height]
        h_cur, c_cur = hidden

        # concatenate along channel axis
        combined = torch.cat([x, h_cur], dim=1)  # cell state
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(
            combined_conv, self.hidden_dim, dim=1)
        # B hidden_dim H W
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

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
                # (in_channel, num_hidden, width, filter_size, stride, layer_norm))
                ConvLSTM_Cell(in_channel, num_hidden[i],  kernel_size=5)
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
            h_t[0], c_t[0] = self.cell_list[0](
                net, (h_t[0], c_t[0]))

            for i in range(1, self.num_layers):
                h_t[i], c_t[i] = self.cell_list[i](
                    h_t[i - 1], (h_t[i], c_t[i]))  # memory

            x_gen = torch.tanh(self.conv_last(
                h_t[self.num_layers - 1]))  # 1x1
            next_frames.append(x_gen)

        # [batch, length, height, width, channel]
        next_frames = torch.stack(next_frames, dim=1)
        loss = self.MSE_criterion(next_frames, frames_tensor)
        return next_frames, loss
