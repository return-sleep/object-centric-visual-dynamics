# Comparison baselines

Inference for seven video-prediction baselines on ballsCF and blocktowerCF. Register the dataset with the repository's dataset tool, then run evaluation from the repository root. Video files stay outside this repository.

## Models and protocol

| Dataset | Conditioning frames | Predicted frames | Backgrounds |
|---|---:|---:|---|
| ballsCF | 3 | 25 or 50 | `plane_0_balls.png` … `plane_3_balls.png` (flat floors) |
| blocktowerCF | 1 | 25 or 50 | `plane_0.png` … `plane_3.png` (perspective floors) |

Pass `--predicted-steps 25` or `--predicted-steps 50`. If the flag is omitted, the value in `configs/<dataset>.yaml` is used. That default is 50.

The two background families are not interchangeable. Local-PSNR uses the family for the dataset being scored. MSE, SSIM, and LPIPS are computed on the full frame and do not use the mask.

A 25-frame run reports the mean of predicted frames 0–25. A 50-frame run also reports frames 25–50. MSE is multiplied by 10³ and LPIPS by 10². The table below is the 50-frame reference. Its 0–25 column is the published score for the first 25 predicted frames.

Struct-VRNN draws 5 latent samples at each step and keeps the one closest to the ground-truth keypoints, then keeps that single trajectory. The random seed is 10. Grid-keypoint draws 5 trajectories with seed 1 and reports the trajectory with the highest mean per-channel PSNR. Both use a test batch of 4.

## Setup

Use the repository environment (Python 3.7, PyTorch 1.11, torchvision 0.12, scikit-image 0.19.2). SSIM for the pixel models and Struct-VRNN calls `multichannel=True`, so keep scikit-image 0.19.2.

```bash
python tools/prepare_dataset.py --dataset ballsCF --source /path/to/CoPhy_112
python tools/prepare_dataset.py --dataset blocktowerCF --source /path/to/CoPhy_112
```

Download the weights archive and extract it into the repository root:

```bash
unzip ocvd-baselines-v1.zip
shasum -a 256 -c baselines/SHA256SUMS
```

Archive SHA-256: `5a1aa21abf3e659722e608dcdfb6a63afd3f470bd0154767602235c7e760918a`

[ocvd-baselines-v1.zip](https://github.com/return-sleep/object-centric-visual-dynamics/releases/download/v1.0.0-baselines/ocvd-baselines-v1.zip)

The archive provides `baselines/weights/<dataset>/<model>.pt` and the perception checkpoints under `baselines/weights/perception/`. PredRNN needs roughly 10 GB of GPU memory. Select the physical GPU with `CUDA_VISIBLE_DEVICES`. The script uses `cuda:0` inside that visible set.

## Run

```bash
python baselines/eval.py --check --dataset ballsCF
python baselines/eval.py --dataset ballsCF --model phydnet --predicted-steps 25
python baselines/eval.py --dataset ballsCF --model phydnet --predicted-steps 50
bash baselines/run.sh --dataset blocktowerCF --model all --predicted-steps 50
```

`--data-root` overrides the path written by `tools/prepare_dataset.py`. It must contain `<id>/ab/rgb.mp4`. Test ids are the 188 lines in `Datasets/CoDy/*_4_samemass_test.txt`.

`--check` prints the background filenames and the foreground fraction of the first test frame. A ballsCF fraction near 0.5 means the wrong floors were loaded.

Outputs go to `baselines/runs/<dataset>/<model>/pred<N>/metric_result.csv`, where `N` is 25 or 50. On the full 188 videos, the script prints the difference against `baselines/expected/` for the windows that were predicted. A 25-frame run is compared only on frames 0–25. ballsCF Grid-keypoint has no reference CSV; the script still writes `metric_result.csv`.

## Reference scores

Each cell is MSE×10³ / Local-PSNR / SSIM / LPIPS×10².

ballsCF:

| Model | 0–25 | 25–50 |
|---|---|---|
| ConvLSTM | 9.037 / 31.273 / 0.920 / 4.767 | 33.704 / 23.920 / 0.851 / 17.603 |
| PredRNN | 7.721 / 32.251 / 0.935 / 3.995 | 29.987 / 24.127 / 0.866 / 16.922 |
| PhyDNet | 10.763 / 30.781 / 0.900 / 6.023 | 35.746 / 23.663 / 0.830 / 19.926 |
| SimVP | 11.621 / 30.651 / 0.890 / 6.094 | 40.742 / 23.386 / 0.785 / 20.222 |
| Struct-VRNN | 34.238 / 22.517 / 0.857 / 17.720 | 37.647 / 21.996 / 0.844 / 18.790 |
| V-CDN | 22.001 / 26.097 / 0.898 / 9.258 | 50.252 / 21.066 / 0.845 / 26.877 |

blocktowerCF:

| Model | 0–25 | 25–50 |
|---|---|---|
| ConvLSTM | 10.104 / 30.532 / 0.935 / 3.507 | 41.894 / 22.922 / 0.863 / 16.462 |
| PredRNN | 10.021 / 31.162 / 0.954 / 2.550 | 42.945 / 22.282 / 0.885 / 14.729 |
| PhyDNet | 25.085 / 24.785 / 0.627 / 28.742 | 64.760 / 21.442 / 0.584 / 39.190 |
| SimVP | 10.437 / 30.146 / 0.932 / 3.223 | 44.839 / 22.243 / 0.855 / 15.221 |
| Struct-VRNN | 12.926 / 27.936 / 0.940 / 3.102 | 28.880 / 23.815 / 0.886 / 9.883 |
| V-CDN | 10.622 / 30.632 / 0.939 / 2.961 | 52.872 / 22.926 / 0.880 / 16.618 |
| Grid-keypoint | 25.799 / 28.889 / 0.932 / 7.297 | 50.970 / 21.084 / 0.855 / 20.320 |
