"""Forward passes for the seven baselines. No training loop."""

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable

from src.baseline_model.ConvLSTM import RNN as ConvLSTM
from src.baseline_model.PhyDNet import ConvLSTM as PhyConvLSTM
from src.baseline_model.PhyDNet import EncoderRNN, PhyCell
from src.baseline_model.PredRNN import RNN as PredRNN
from src.baseline_model.Simvp_model import SimVP
from src.baseline_model.vcdn_Keypoints import DynaNetGNN
from src.KeypointNet.Derendering import Derendering


def _device_of(name):
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def _retarget(module, device):
    module.to(device)
    for submodule in module.modules():
        if hasattr(submodule, "device"):
            submodule.device = device
    module.eval()
    return module


class Cfg(object):
    pass


def _rss_mask(batch, total_length, input_length, device):
    mask = torch.zeros(
        batch, total_length - 2, 4 * 4 * 3, 112 // 4, 112 // 4, device=device)
    if input_length > 1:
        mask[:, : input_length - 1] = 1.0
    return mask


def reshape_patch(img_tensor, patch_size):
    b, t, c, h, w = img_tensor.shape
    a = img_tensor.reshape(b, t, c, h // patch_size, patch_size, w // patch_size, patch_size)
    bten = a.permute(0, 1, 4, 6, 2, 3, 5)
    return bten.reshape(b, t, patch_size * patch_size * c, h // patch_size, w // patch_size)


def reshape_patch_back(patch_tensor, patch_size):
    patch_tensor = patch_tensor.permute(0, 1, 3, 4, 2)
    batch_size, seq_length, patch_height, patch_width, channels = patch_tensor.shape
    img_channels = channels // (patch_size * patch_size)
    a = patch_tensor.reshape(
        batch_size, seq_length, patch_height, patch_width, patch_size, patch_size, img_channels)
    b = a.permute(0, 1, 2, 4, 3, 5, 6)
    img = b.reshape(
        batch_size, seq_length, patch_height * patch_size, patch_width * patch_size, img_channels)
    return img.permute(0, 1, 4, 2, 3)


def load_convlstm(path, device, observed, predicted):
    cfg = Cfg()
    cfg.patchsize = 4
    cfg.img_channel = 3
    cfg.img_width = 112
    cfg.input_length = observed
    cfg.total_length = observed + predicted
    cfg.reverse_scheduled_sampling = 1
    model = ConvLSTM(3, [128, 64, 64], cfg).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model, cfg


def load_predrnn(path, device, observed, predicted):
    cfg = Cfg()
    cfg.patchsize = 4
    cfg.img_channel = 3
    cfg.img_width = 112
    cfg.input_length = observed
    cfg.total_length = observed + predicted
    cfg.reverse_scheduled_sampling = 1
    model = PredRNN(4, [128, 128, 128, 128], cfg).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model, cfg


def predict_rnn(model, cfg, clip):
    """clip: 1,T,C,H,W. Returns future prediction 1,horizon,C,H,W."""
    rgb = clip[:, : cfg.total_length]
    mask = _rss_mask(rgb.shape[0], cfg.total_length, cfg.input_length, rgb.device)
    nxt, _ = model(reshape_patch(rgb, cfg.patchsize), mask)
    img = reshape_patch_back(nxt, cfg.patchsize)
    return img[:, cfg.input_length:]


def load_phydnet(path, device):
    phycell = PhyCell(
        input_shape=(28, 28), input_dim=64, F_hidden_dims=[49],
        n_layers=1, kernel_size=(7, 7), device=device)
    convcell = PhyConvLSTM(
        input_shape=(28, 28), input_dim=64, hidden_dims=[128, 64],
        n_layers=2, kernel_size=(3, 3), device=device)
    model = EncoderRNN(phycell, convcell, device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def predict_phydnet(model, clip, observed, predicted):
    given = clip[:, :observed]
    for ei in range(given.shape[1] - 1):
        model(given[:, ei], ei == 0)
    decoder_input = given[:, -1]
    force_first = observed == 1
    frames = []
    for _ in range(predicted):
        _, _, output_image, _, _ = model(decoder_input, force_first)
        decoder_input = output_image
        frames.append(output_image)
    return torch.stack(frames, dim=1)


def load_simvp(path, device, observed):
    model = SimVP(shape_in=(observed, 3, 112, 112)).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def predict_simvp(model, clip, observed, predicted):
    window = clip[:, :observed]
    chunks = []
    steps = int(np.ceil(predicted / float(observed)))
    for _ in range(steps):
        window = model(window)
        chunks.append(window)
    pred = torch.stack(chunks, dim=1).reshape(clip.shape[0], -1, 3, 112, 112)
    return pred[:, :predicted]


def load_vcdn(weight, perception, device):
    perception_net = Derendering(
        n_keypoints=4, mode="fixed", n_coefficients=0, device=device).to(device)
    perception_net.load_state_dict(torch.load(perception, map_location=device))
    perception_net.eval()
    model = DynaNetGNN(4).to(device)
    model.load_state_dict(torch.load(weight, map_location=device))
    model.eval()
    return model, perception_net


def predict_vcdn(model, perception, clip, observed, predicted):
    """clip is 1,T,C,H,W. Returns horizon,C,H,W on the same device."""
    rgb = clip[0]
    given = rgb[:observed]
    static_feature = perception.get_features_only(given[0:1])
    state = perception.get_keypoints_only(given)[0].unsqueeze(0)
    _, out_hat = model(state, horizon=predicted)
    rec_state = out_hat[..., :2].squeeze()
    rec = perception.create_img(
        static_feature.repeat(predicted, 1, 1, 1), rec_state[..., :2], None)
    return rec


def _load_latent(path, device):
    saved = torch.load(path, map_location=device)
    keys = [
        "build_images_to_keypoints_net",
        "keypoints_to_images_net",
        "rnn_cell",
        "keypoint_decoder",
        "prior_net",
        "posterior_net",
    ]
    return {key: _retarget(saved[key], device) for key in keys}


def load_struct(path, device):
    return _load_latent(path, device)


def load_grid(path, device):
    return _load_latent(path, device)


def _cal_delta_xy(keypoints_np, width):
    snapped = np.zeros_like(keypoints_np)
    snapped[:, :, 0] = np.round((1 + keypoints_np[:, :, 0]) * (width - 1) / 2)
    snapped[:, :, 1] = np.round((1 - keypoints_np[:, :, 1]) * (width - 1) / 2)
    snapped[:, :, 0] = snapped[:, :, 0] / (width - 1) * 2 - 1
    snapped[:, :, 1] = 1 - snapped[:, :, 1] / (width - 1) * 2
    return snapped - keypoints_np


def _eval_seq(gt, pred, data_range=2.0):
    from skimage.metrics import peak_signal_noise_ratio as psnr_metric
    from skimage.metrics import structural_similarity as ssim_metric

    steps = len(gt)
    batch = gt[0].shape[0]
    ssim = np.zeros((batch, steps))
    psnr = np.zeros((batch, steps))
    for i in range(batch):
        for t in range(steps):
            channels = gt[t][i].shape[0]
            for c in range(channels):
                ssim[i, t] += ssim_metric(gt[t][i][c], pred[t][i][c], data_range=data_range)
                psnr[i, t] += psnr_metric(gt[t][i][c], pred[t][i][c], data_range=data_range)
            ssim[i, t] /= channels
            psnr[i, t] /= channels
    return ssim, psnr


def struct_val(modules, x, observed, predicted):
    """x is T,B,C,H,W. Returns gt/rec as B,nsample,T,C,H,W and psnr B,nsample,T."""
    enc = modules["build_images_to_keypoints_net"]
    dec = modules["keypoints_to_images_net"]
    rnn_cell = modules["rnn_cell"]
    keypoint_decoder = modules["keypoint_decoder"]
    prior_net = modules["prior_net"]
    posterior_net = modules["posterior_net"]
    n_eval = observed + predicted
    _, batch, channels, height, width = x.shape
    nsample = 1
    bom = 5
    test_batch = batch
    num_rnn_units = 512

    observed_kp = []
    gt_kp = []
    for i in range(observed):
        keypoints, _ = enc(x[i])
        observed_kp.append(keypoints.detach())
    for i in range(n_eval):
        keypoints, _ = enc(x[i])
        gt_kp.append(keypoints.detach())

    gt_img = torch.zeros(batch, nsample, n_eval, channels, height, width, device=x.device)
    rec_img = torch.zeros(batch, nsample, n_eval, channels, height, width, device=x.device)
    psnr = np.zeros((batch, nsample, n_eval))
    for s in range(nsample):
        gen_seq = []
        gt_seq = []
        rnn_state = torch.zeros(test_batch, num_rnn_units, device=x.device)
        for t in range(n_eval):
            input_keypoints = gt_kp[t]
            b, k, state = input_keypoints.shape
            flat = input_keypoints.view(-1, k * state)
            mean_prior, std_prior = prior_net(rnn_state)
            if t < observed:
                mean, std = posterior_net(rnn_state, flat)
            else:
                mean = mean_prior.detach()
                std = std_prior.detach()
            latents = []
            losses = []
            for _ in range(bom):
                eps = Variable(std.data.new(std.size()).normal_())
                eps = eps * std + mean
                latents.append(eps)
                decoded = keypoint_decoder(rnn_state, eps).detach()
                losses.append(torch.mean((flat - decoded) ** 2, dim=-1))
            _, best_index = torch.min(torch.stack(losses), dim=0)
            best_index = best_index.detach().cpu().numpy()
            best_latent = torch.stack([latents[best_index[j]][j] for j in range(b)])
            best_flat = keypoint_decoder(rnn_state, best_latent)
            keypoints_for_rnn = flat if t < observed else best_flat
            rnn_state = rnn_cell(rnn_state, best_latent, keypoints_for_rnn)
            image = dec(
                keypoints_for_rnn.view(-1, k, state),
                x[observed - 1],
                observed_kp[observed - 1],
            ).detach()
            image = torch.clamp(image, -1, 1)
            gen_seq.append(image.data.cpu().numpy())
            gt_seq.append(x[t].data.cpu().numpy())
            gt_img[:, s, t] = x[t]
            rec_img[:, s, t] = image
        _, psnr[:, s, :] = _eval_seq(gt_seq, gen_seq)
    return gt_img, rec_img, psnr


def grid_val(modules, x, observed, predicted):
    """Same selection rule as the published grid evaluation.

    Hidden state is initialized at test batch size, then batch_size is set
    back to 1 before the rollout. nsample is 5.
    """
    enc = modules["build_images_to_keypoints_net"]
    dec = modules["keypoints_to_images_net"]
    rnn_cell = modules["rnn_cell"]
    keypoint_decoder = modules["keypoint_decoder"]
    prior_net = modules["prior_net"]
    posterior_net = modules["posterior_net"]
    n_eval = observed + predicted
    _, batch, channels, height, width = x.shape
    nsample = 5
    test_batch = batch
    img_w = 112
    reso = 112
    num_keypoints = 4
    run_batch = 1

    def snap(frame):
        keypoints, _ = enc(frame)
        delta = _cal_delta_xy(keypoints.data.cpu().numpy(), img_w)
        return (keypoints + torch.as_tensor(delta, dtype=keypoints.dtype, device=frame.device)).detach()

    observed_kp = [snap(x[i]) for i in range(observed)]
    gt_kp = [snap(x[i]) for i in range(n_eval)]
    gt_img = torch.zeros(batch, nsample, n_eval, channels, height, width, device=x.device)
    rec_img = torch.zeros(batch, nsample, n_eval, channels, height, width, device=x.device)
    psnr = np.zeros((batch, nsample, n_eval))

    for s in range(nsample):
        gen_seq = []
        gt_seq = []
        rnn_cell.batch_size = test_batch
        rnn_cell.hidden = rnn_cell.init_hidden()
        rnn_cell.batch_size = run_batch
        rnn_state = rnn_cell.hidden[0][0]
        for i in range(n_eval):
            if i < observed:
                observed_np = observed_kp[i].data.cpu().numpy()
                observed_np[:, :, 0] = np.round((1 + observed_np[:, :, 0]) * (reso - 1) / 2)
                observed_np[:, :, 1] = np.round((1 - observed_np[:, :, 1]) * (reso - 1) / 2)
                observed_np = np.clip(observed_np, 0, reso - 1)
                point_id = (observed_np[:, :, 0] + observed_np[:, :, 1] * reso).flatten().astype(int)
                heat = np.zeros((test_batch, num_keypoints, reso, reso))
                flat = heat.reshape(test_batch * num_keypoints, -1)
                flat[np.arange(test_batch * num_keypoints), point_id] = 1
                heat = flat.reshape(test_batch, num_keypoints, reso, reso)
                heat_batch = torch.as_tensor(heat, dtype=torch.float32, device=x.device)
                keypoints = observed_kp[i]
                mean, std = posterior_net(rnn_state, heat_batch)
            else:
                mean_prior, std_prior = prior_net(rnn_state)
                mean = mean_prior.detach()
                std = std_prior.detach()
            eps = Variable(std.data.new(std.size()).normal_())
            eps = eps * std + mean
            if i >= observed:
                decoded = keypoint_decoder(rnn_state, eps).detach()
                decoded = torch.exp(decoded).data.cpu().numpy()
                point_id = np.argmax(decoded, axis=-1)
                keypoints_np = np.zeros((test_batch, num_keypoints, 2))
                keypoints_np[:, :, 0] = point_id % reso / (reso - 1) * 2 - 1
                keypoints_np[:, :, 1] = 1 - point_id // reso / (reso - 1) * 2
                keypoints = torch.as_tensor(keypoints_np, dtype=torch.float32, device=x.device)
                heat = np.zeros((test_batch, num_keypoints, reso, reso))
                flat = heat.reshape(test_batch * num_keypoints, -1)
                chosen = point_id.flatten().astype(int)
                flat[np.arange(test_batch * num_keypoints), chosen] = 1
                heat = flat.reshape(test_batch, num_keypoints, reso, reso)
                heat_batch = torch.as_tensor(heat, dtype=torch.float32, device=x.device)
            rnn_state = rnn_cell(heat_batch, eps)
            image = dec(keypoints, x[observed - 1], observed_kp[observed - 1]).detach()
            image = torch.clamp(image, -1, 1)
            gen_seq.append(image.data.cpu().numpy())
            gt_seq.append(x[i].data.cpu().numpy())
            gt_img[:, s, i] = x[i]
            rec_img[:, s, i] = image
        _, psnr[:, s, :] = _eval_seq(gt_seq, gen_seq)
    return gt_img, rec_img, psnr


def seed_all(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
