import torch
import torch.nn as nn
from torch.autograd import Variable
import Struct_VRNN.ops as ops
import Struct_VRNN.hyperparameters as hyperparameters
import torch.nn.functional as F
import numpy as np

class build_prior_net(nn.Module):
    def __init__(self, cfg):
        super(build_prior_net, self).__init__()
        self.embed = nn.Linear(cfg.num_rnn_units, cfg.prior_net_dim)
        self.embed1 = nn.Linear(cfg.prior_net_dim, cfg.latent_code_size)
        self.embed2 = nn.Linear(cfg.prior_net_dim, cfg.latent_code_size)

    def forward(self, rnn_state):
        hidden = F.relu(self.embed(rnn_state))
        means = self.embed1(hidden)
        stds = F.softplus(self.embed2(hidden)) + 1e-4
        return means, stds

class build_posterior_net(nn.Module):
    """Incorporates observed information into the latent belief.

        rnn_state[t-1], observed_keypoints[t] --> posterior_mean[t], posterior_std[t]

        Args:
            cfg: Hyperparameter ConfigDict.

        Returns:
            Keras Model object.
    """

    def __init__(self, cfg, keypoint_dim=3):
        super(build_posterior_net, self).__init__()
        self.emb = nn.Linear(
            cfg.num_rnn_units+cfg.num_keypoints * keypoint_dim, cfg.posterior_net_dim)
        self.emb1 = nn.Linear(cfg.posterior_net_dim, cfg.latent_code_size)
        self.emb2 = nn.Linear(cfg.posterior_net_dim, cfg.latent_code_size)

    def forward(self, rnn_state, keypoints):
        hidden = torch.cat([rnn_state, keypoints], dim=1)
        hidden = F.relu(self.emb(hidden))
        means = self.emb1(hidden)
        stds = F.softplus(self.emb2(hidden)) + 1e-4
        return means, stds

class build_decoder(nn.Module):
    """Decodes keypoints from the latent belief.

        rnn_state[t-1], latent_code[t] --> keypoints[t]

        Args:
            cfg: Hyperparameter ConfigDict.

        Returns:
            Keras Model object.
    """

    def __init__(self, cfg, keypoint_dim=3):
        super(build_decoder, self).__init__()
        self.emb = nn.Linear(
            cfg.num_rnn_units+cfg.latent_code_size, 128)
        self.emb1 = nn.Linear(128, cfg.num_keypoints * keypoint_dim)

    def forward(self, rnn_state, latent_code):
        hidden = torch.cat([rnn_state, latent_code], dim=1)
        hidden1 = F.relu(self.emb(hidden))
        output = torch.tanh(self.emb1(hidden1))
        return output

class build_rnn(nn.Module):
    """Builds the VRNN dynamics model.

        The model takes observed keypoints from the keypoint detector as input and
        returns keypoints decoded from the model's latent belief. The model only uses
        the observed keypoints for the first cfg.observed_steps steps. For remaining
        cfg.predicted_steps steps, it predicts keypoints using only the dynamics
        model.

        Args:
            cfg: Hyperparameter ConfigDict.

        Returns:
            A tf.keras.Model and the KL loss tensor.
    """

    def __init__(self, cfg, device='cpu', keypoint_dim=3):
        super(build_rnn, self).__init__()
        self.rnn_cell = nn.GRUCell(input_size=cfg.num_keypoints *
                                   keypoint_dim+cfg.latent_code_size, hidden_size=cfg.num_rnn_units)
        self.device = device
        self.batch_size = cfg.batch_size
        self.hidden_size = cfg.num_rnn_units

    def forward(self, rnn_state, latent_code, keypoints):
        rnn_input = torch.cat([keypoints, latent_code], dim=1)
        rnn_output = self.rnn_cell(rnn_input, rnn_state)
        return rnn_output
    # def init_hidden(self):
    #     hidden = []
    #     hidden = torch.zeros(self.batch_size, self.hidden_size,  device=self.device)
    #     return hidden

# def kl_criterion(mu1, stds1, mu2, stds2):
#     # KL( N(mu_1, sigma2_1) || N(mu_2, sigma2_2)) =
#     #   log( sqrt(
#     #
#     kld = torch.log(stds2/stds1) + (stds1**2 +
#                                     (mu1 - mu2)**2)/(2*stds2**2) - 1/2
#     return kld.sum()

# def ScheduledSampling(inputs, train_step, p_true_start=1.0, p_true_end=0.2, ramp_steps=10000):
#     true, pred = inputs
#     ramp = train_step / ramp_steps
#     ramp = np.min(ramp, 1.0)
# # 1.O 0.2
#     p_true = p_true_start - (p_true_start - p_true_end) * ramp
#     rand_p = np.random.random(1)
#     return_true = rand_p < p_true
#     #return_true = torch.less(torch.random.uniform([]), p_true)
#     if return_true:
#         return true
#     else:
#         return pred

# device = 'cpu'
# keypoint_dim = 3
# cfg = hyperparameters.get_config()
# prior_net = build_prior_net(cfg)
# posterior_net = build_posterior_net(cfg, keypoint_dim=keypoint_dim)
# decoder = build_decoder(cfg, keypoint_dim=keypoint_dim)
# rnn_cell = build_rnn(cfg, device, keypoint_dim=keypoint_dim)

# # B T K 3

# num_timesteps = cfg.observed_steps + cfg.predicted_steps
# input_keypoints_stack = torch.rand(
#     cfg.batch_size, num_timesteps, cfg.num_keypoints, keypoint_dim)
# # T (B,K,3)
# input_keypoints_list = [input_keypoints_stack[:, t]
#                         for t in range(num_timesteps)]

# # rnn_state = rnn_cell.init_hidden() #
# # self.device= device
# # self.batch_size = cfg.batch_size
# # self.hidden_size = cfg.num_rnn_units
# # rnn_state = None
# rnn_state = torch.zeros(cfg.batch_size, cfg.num_rnn_units).to(device)
# output_keypoints_list = [None] * num_timesteps
# kl_div_list = [None] * cfg.observed_steps
# epoch = 0
# step_per_epoch = 1300
# i = 0
# train_step = epoch + step_per_epoch*i
# for t in range(cfg.observed_steps):
#     input_keypoints = input_keypoints_list[t]
#     _, K, S = input_keypoints.shape
#     # B K*3
# observed_keypoints_flat = input_keypoints.view(-1, K*S) #
#     mean_prior, std_prior = prior_net(rnn_state)
#     mean, std = posterior_net(rnn_state, observed_keypoints_flat)
#     kl_divergence = kl_criterion(mean_prior, std_prior, mean, std)

#     sampled_latent_list = []
#     sampled_keypoints_flat_list = []
#     sample_losses = []
#     for j in range(cfg.num_samples_for_bom):
#         eps = Variable(std.data.new(std.size()).normal_())
#         eps = eps * std + mean
#         sampled_latent_list.append(eps)  # N B latent_code_size
#         # B K*3
#         sampled_keypoints_flat = decoder(rnn_state, eps).detach()
#         sample_losses.append(
#             torch.mean((observed_keypoints_flat-sampled_keypoints_flat)**2, dim=-1))
#     # N B
#     _, best_sample_ind = torch.min(torch.stack(sample_losses), dim=0)
#     best_sample_ind = best_sample_ind.detach().cpu().numpy()
#     # B
#     best_latent = torch.stack([sampled_latent_list[best_sample_ind[j]][j]
#                                for j in range(cfg.batch_size)])
# best_keypoints_flat = decoder(rnn_state, best_latent) # B K*3
#     keypoints_for_rnn = ScheduledSampling([
#         observed_keypoints_flat, best_keypoints_flat], train_step, p_true_start=cfg.scheduled_sampling_p_true_start_obs,
#         p_true_end=cfg.scheduled_sampling_p_true_end_obs,
#         ramp_steps=cfg.scheduled_sampling_ramp_steps)
#     rnn_state = rnn_cell(rnn_state, best_latent, keypoints_for_rnn)
#     output_keypoints_list[t] = best_keypoints_flat.view(-1, K, S)
#     kl_div_list[t] = kl_divergence

# for t in range(cfg.observed_steps, num_timesteps):
#     input_keypoints = input_keypoints_list[t]
#     _, K, S = input_keypoints.shape
#     # B K*3
# observed_keypoints_flat = input_keypoints.view(-1, K*S) #
#     mean_prior, std_prior = prior_net(rnn_state)
#     mean = mean_prior.detach()
#     std = std_prior.detach()
#     kl_divergence = None
#     sampled_latent_list = []
#     sampled_keypoints_flat_list = []
#     sample_losses = []

#     for j in range(cfg.num_samples_for_bom):
#         eps = Variable(std.data.new(std.size()).normal_())
#         eps = eps * std + mean
#         sampled_latent_list.append(eps)  # N B latent_code_size
#         # B K*3
#         sampled_keypoints_flat = decoder(rnn_state, eps).detach()
#         sample_losses.append(
#             torch.mean((observed_keypoints_flat-sampled_keypoints_flat)**2, dim=-1))
#     # N B
#     _, best_sample_ind = torch.min(torch.stack(sample_losses), dim=0)
#     best_sample_ind = best_sample_ind.detach().cpu().numpy()
#     # B
#     best_latent = torch.stack([sampled_latent_list[best_sample_ind[j]][j]
#                                for j in range(cfg.batch_size)])
# best_keypoints_flat = decoder(rnn_state, best_latent) # B K*3
#     keypoints_for_rnn = ScheduledSampling([
#         observed_keypoints_flat, best_keypoints_flat], train_step, p_true_start=cfg.scheduled_sampling_p_true_start_pred,
#         p_true_end=cfg.scheduled_sampling_p_true_end_pred,
#         ramp_steps=cfg.scheduled_sampling_ramp_steps)
#     rnn_state = rnn_cell(rnn_state, best_latent, keypoints_for_rnn)
#     output_keypoints_list[t] = best_keypoints_flat.view(-1, K, S)
