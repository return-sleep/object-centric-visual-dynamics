"""Image metrics. Local-PSNR uses the background family of the dataset being scored.

ballsCF uses Datasets/CoDy/backgrounds/plane_{0,1,2,3}_balls.png (flat floors).
blocktowerCF uses Datasets/CoDy/backgrounds/plane_{0,1,2,3}.png (perspective floors).
The two families are not interchangeable. The mask is never taken from the other dataset.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from paths import BACKGROUND_DIR, background_names, metric_windows
import numpy as np
import pandas as pd
import skimage.morphology
import torch
import torch.nn as nn
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


class Backgrounds(object):
    def __init__(self, background_dir=None):
        if background_dir is None:
            background_dir = BACKGROUND_DIR
        self.dir = Path(background_dir)
        self._cache = {}

    def files(self, dataset):
        names = background_names(dataset)
        paths = [self.dir / name for name in names]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError("backgrounds missing: %s" % missing)
        return paths

    def images(self, dataset):
        if dataset not in self._cache:
            self._cache[dataset] = [
                plt.imread(str(path))[..., :3] for path in self.files(dataset)
            ]
        return self._cache[dataset]


def remove_background(rgb, dataset, backgrounds):
    """rgb is T,H,W,C in [-1, 1]. Returns a T,H,W,1 boolean mask.

    The closest of the four backgrounds is chosen by mean squared error over
    every frame in `rgb`. Callers that pass one video-frame at a time get a
    per-video mask. Callers that stack the whole test set get one mask for
    that timestep, which is how the original per-frame scoring was written.
    """
    rgb01 = (rgb + 1) / 2
    library = backgrounds.images(dataset)
    error = [((rgb01 - b.reshape((1, 112, 112, 3))) ** 2).mean() for b in library]
    background = library[int(np.argmin(error))]
    difference = ((rgb01 - background.reshape((1, 112, 112, 3))) ** 2).sum(-1)
    difference = difference > 0.1
    for t in range(difference.shape[0]):
        difference[t] = skimage.morphology.binary_closing(difference[t])
    return difference.reshape((difference.shape[0], 112, 112, 1))


def _ssim(gt, pred, api):
    if api == "channel_axis":
        return structural_similarity(gt, pred, data_range=2, channel_axis=-1)
    return structural_similarity(gt, pred, data_range=2, multichannel=True)


def score_batch(gt, pred, dataset, backgrounds, loss_fn, psnr_eps, ssim_api):
    """gt, pred: N,C,H,W in [-1, 1]. Returns means over the batch."""
    device = next(loss_fn.parameters()).device
    gt = gt.detach().to(device)
    pred = pred.detach().to(device)
    gt_np = gt.detach().cpu().numpy().transpose(0, 2, 3, 1)
    pred_np = pred.detach().cpu().numpy().transpose(0, 2, 3, 1)
    mask = remove_background(gt_np, dataset, backgrounds)
    n = gt_np.shape[0]
    psnr, local, ssim = [], [], []
    for b in range(n):
        pred_b = pred_np[b] + (1e-4 if psnr_eps else 0.0)
        psnr.append(peak_signal_noise_ratio(gt_np[b], pred_b, data_range=2))
        local.append(peak_signal_noise_ratio(
            gt_np[b] * mask[b],
            pred_np[b] * mask[b] + 1e-4,
            data_range=2,
        ))
        ssim.append(_ssim(gt_np[b], pred_np[b], ssim_api))
    mse = nn.MSELoss()(gt, pred).item()
    lpips = loss_fn(gt, pred).mean().item()
    return {
        "PSNR": float(np.mean(psnr)),
        "Local_PSNR": float(np.mean(local)),
        "SSIM": float(np.mean(ssim)),
        "LPIPS": float(lpips),
        "MSE": float(mse),
    }


def rows_from_stream(records, n_frames):
    """records is video-major, frame-minor, one scalar already averaged in-batch."""
    frame = {}
    for key in ("PSNR", "Local_PSNR", "SSIM", "LPIPS", "MSE"):
        vals = np.asarray([row[key] for row in records], dtype=np.float64)
        frame[key] = vals.reshape(-1, n_frames).mean(axis=0)
    return pd.DataFrame(frame)


def rows_from_frames(records):
    return pd.DataFrame(records)


def summarize(frame_df):
    out = {}
    for name, sl in metric_windows(len(frame_df)):
        part = frame_df.iloc[sl]
        out[name] = {
            "MSE": float(part["MSE"].mean() * 1000),
            "Local_PSNR": float(part["Local_PSNR"].mean()),
            "SSIM": float(part["SSIM"].mean()),
            "LPIPS": float(part["LPIPS"].mean() * 100),
        }
    return out


def print_summary(title, summary):
    print(title)
    print("window   MSE*1e3   L-PSNR    SSIM     LPIPS*1e2")
    for name in summary:
        row = summary[name]
        print("%-8s %8.3f  %8.3f  %7.4f  %8.3f" % (
            name, row["MSE"], row["Local_PSNR"], row["SSIM"], row["LPIPS"]))


def compare_expected(summary, expected_csv):
    ref = pd.read_csv(expected_csv)
    ref_sum = summarize(ref)
    print("delta vs %s (this - reference)" % expected_csv)
    print("window   dMSE     dL-PSNR   dSSIM     dLPIPS")
    for name in summary:
        if name not in ref_sum:
            continue
        a, b = summary[name], ref_sum[name]
        print("%-8s %8.3f  %8.3f  %8.4f  %8.3f" % (
            name,
            a["MSE"] - b["MSE"],
            a["Local_PSNR"] - b["Local_PSNR"],
            a["SSIM"] - b["SSIM"],
            a["LPIPS"] - b["LPIPS"],
        ))
